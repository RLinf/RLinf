// Copyright 2026 The RLinf Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Minimal guest daemon for RLinf L1/L2/L3 sandboxes.
//!
//! Speaks a compact length-prefixed binary protocol over a Unix Domain Socket
//! (`--uds <path> --workspace <dir>`) with zero external crate dependencies so
//! it compiles offline anywhere and mounts read-only into unmodified container
//! images.

use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::os::unix::io::FromRawFd;
use std::os::unix::net::UnixListener;
use std::os::unix::process::CommandExt;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::{Duration, Instant};

const OP_HEALTH: u8 = 0x01;
const OP_EXEC: u8 = 0x02;
const OP_FS_PUT: u8 = 0x03;
const OP_FS_GET: u8 = 0x04;
const OP_RESET: u8 = 0x05;
const OP_SHUTDOWN: u8 = 0x06;
const OP_TUNNEL: u8 = 0x07;
const OP_WAKEUP: u8 = 0x08;

const AF_VSOCK: i32 = 40;
const SOCK_STREAM: i32 = 1;
const SOCK_CLOEXEC: i32 = 0x80000;
const VMADDR_CID_ANY: u32 = 0xFFFF_FFFF;
const CLOCK_REALTIME: i32 = 0;
const F_GETFD: i32 = 1;
const F_SETFD: i32 = 2;
const FD_CLOEXEC: i32 = 1;
const F_GETFL: i32 = 3;
const F_SETFL: i32 = 4;
const O_NONBLOCK: i32 = 0x800;

const STATUS_OK: u8 = 0x00;
const STATUS_ERR: u8 = 0x01;

const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;
const MAX_OUTPUT_BYTES: u64 = 16 * 1024 * 1024;

const SIGTERM: i32 = 15;
const SIGKILL: i32 = 9;
const WNOHANG: i32 = 1;

static SHUTDOWN: AtomicBool = AtomicBool::new(false);
// Held in read mode while any `handle_exec` owns a live `Child` so background
// PID-1 zombie reaping (`waitpid(-1)`) cannot steal its exit status.
static EXEC_LOCK: RwLock<()> = RwLock::new(());

#[repr(C)]
struct SockaddrVm {
    svm_family: u16,
    svm_reserved1: u16,
    svm_port: u32,
    svm_cid: u32,
    svm_flags: u8,
    svm_zero: [u8; 3],
}

#[repr(C)]
struct Timespec {
    tv_sec: i64,
    tv_nsec: i64,
}

extern "C" {
    fn setsid() -> i32;
    fn kill(pid: i32, sig: i32) -> i32;
    fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
    fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
    fn socket(domain: i32, ty: i32, protocol: i32) -> i32;
    fn bind(sockfd: i32, addr: *const SockaddrVm, addrlen: u32) -> i32;
    fn listen(sockfd: i32, backlog: i32) -> i32;
    fn accept(sockfd: i32, addr: *mut SockaddrVm, addrlen: *mut u32) -> i32;
    fn close(fd: i32) -> i32;
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
    fn clock_settime(clk_id: i32, tp: *const Timespec) -> i32;
    fn getpid() -> i32;
}

extern "C" fn handle_sigterm(_sig: i32) {
    SHUTDOWN.store(true, Ordering::SeqCst);
}

fn reap_zombies() {
    let Ok(_guard) = EXEC_LOCK.try_write() else {
        return;
    };
    let mut status: i32 = 0;
    loop {
        let rc = unsafe { waitpid(-1, &mut status as *mut i32, WNOHANG) };
        if rc <= 0 {
            break;
        }
    }
}

fn read_u32_le(buf: &[u8], pos: &mut usize) -> io::Result<u32> {
    if *pos + 4 > buf.len() {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated u32"));
    }
    let val = u32::from_le_bytes([buf[*pos], buf[*pos + 1], buf[*pos + 2], buf[*pos + 3]]);
    *pos += 4;
    Ok(val)
}

fn read_u16_le(buf: &[u8], pos: &mut usize) -> io::Result<u16> {
    if *pos + 2 > buf.len() {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated u16"));
    }
    let val = u16::from_le_bytes([buf[*pos], buf[*pos + 1]]);
    *pos += 2;
    Ok(val)
}

fn read_bytes<'a>(buf: &'a [u8], pos: &mut usize, len: usize) -> io::Result<&'a [u8]> {
    if *pos + len > buf.len() {
        return Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "truncated slice",
        ));
    }
    let slice = &buf[*pos..*pos + len];
    *pos += len;
    Ok(slice)
}

fn read_u64_le(buf: &[u8], pos: &mut usize) -> io::Result<u64> {
    if *pos + 8 > buf.len() {
        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "truncated u64"));
    }
    let val = u64::from_le_bytes([
        buf[*pos],
        buf[*pos + 1],
        buf[*pos + 2],
        buf[*pos + 3],
        buf[*pos + 4],
        buf[*pos + 5],
        buf[*pos + 6],
        buf[*pos + 7],
    ]);
    *pos += 8;
    Ok(val)
}

fn send_frame<S: Write>(stream: &mut S, body: &[u8]) -> io::Result<()> {
    let len_bytes = (body.len() as u32).to_le_bytes();
    stream.write_all(&len_bytes)?;
    stream.write_all(body)?;
    stream.flush()
}

fn encode_err(msg: &str) -> Vec<u8> {
    let b = msg.as_bytes();
    let mut out = Vec::with_capacity(5 + b.len());
    out.push(STATUS_ERR);
    out.extend_from_slice(&(b.len() as u32).to_le_bytes());
    out.extend_from_slice(b);
    out
}

/// Resolve a user-supplied path inside `workspace_root`, rejecting `..` and symlink escapes.
fn resolve_confined_path(workspace_root: &Path, requested: &str) -> io::Result<PathBuf> {
    let canon_root = fs::canonicalize(workspace_root)?;
    let raw = Path::new(requested);
    let mut normalized = PathBuf::new();
    let base = if raw.is_absolute() {
        raw.to_path_buf()
    } else {
        canon_root.join(raw)
    };
    for comp in base.components() {
        match comp {
            Component::Prefix(p) => normalized.push(p.as_os_str()),
            Component::RootDir => normalized.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "path traversal ('..') is forbidden",
                ));
            }
            Component::Normal(part) => normalized.push(part),
        }
    }
    if let Ok(rel) = normalized.strip_prefix(workspace_root) {
        normalized = canon_root.join(rel);
    }
    if !normalized.starts_with(&canon_root) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "path '{}' escapes workspace '{}'",
                requested,
                workspace_root.display()
            ),
        ));
    }

    let mut cur = normalized.as_path();
    let mut tail: Vec<&std::ffi::OsStr> = Vec::new();
    let resolved_base = loop {
        match fs::symlink_metadata(cur) {
            Ok(_) => {
                let canon_cur = fs::canonicalize(cur).map_err(|_| {
                    io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        format!("unresolvable symlink in path '{}'", requested),
                    )
                })?;
                if !canon_cur.starts_with(&canon_root) {
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        format!(
                            "symlink path '{}' escapes workspace '{}'",
                            requested,
                            workspace_root.display()
                        ),
                    ));
                }
                break canon_cur;
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                if let Some(name) = cur.file_name() {
                    tail.push(name);
                }
                match cur.parent() {
                    Some(p) => cur = p,
                    None => {
                        return Err(io::Error::new(
                            io::ErrorKind::PermissionDenied,
                            format!("path '{}' has no existing ancestor", requested),
                        ));
                    }
                }
            }
            Err(e) => return Err(e),
        }
    };

    let mut resolved = resolved_base;
    for part in tail.into_iter().rev() {
        resolved.push(part);
    }
    if !resolved.starts_with(&canon_root) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "path '{}' escapes workspace '{}'",
                requested,
                workspace_root.display()
            ),
        ));
    }
    Ok(resolved)
}

fn handle_exec(payload: &[u8], workspace_root: &Path) -> Vec<u8> {
    let mut pos = 0usize;
    let timeout_ms = match read_u32_le(payload, &mut pos) {
        Ok(v) => v as u64,
        Err(e) => return encode_err(&e.to_string()),
    };
    let cwd_len = match read_u32_le(payload, &mut pos) {
        Ok(v) => v as usize,
        Err(e) => return encode_err(&e.to_string()),
    };
    let cmd_len = match read_u32_le(payload, &mut pos) {
        Ok(v) => v as usize,
        Err(e) => return encode_err(&e.to_string()),
    };
    let cwd_str = match read_bytes(payload, &mut pos, cwd_len)
        .and_then(|b| std::str::from_utf8(b).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e)))
    {
        Ok(s) => s,
        Err(e) => return encode_err(&e.to_string()),
    };
    let cmd_str = match read_bytes(payload, &mut pos, cmd_len)
        .and_then(|b| std::str::from_utf8(b).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e)))
    {
        Ok(s) => s,
        Err(e) => return encode_err(&e.to_string()),
    };

    let run_cwd = if cwd_str.is_empty() {
        workspace_root.to_path_buf()
    } else {
        match resolve_confined_path(workspace_root, cwd_str) {
            Ok(p) => p,
            Err(e) => return encode_err(&e.to_string()),
        }
    };

    let mut command = Command::new("/bin/sh");
    command
        .arg("-c")
        .arg(cmd_str)
        .current_dir(&run_cwd)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    // Place every command in its own session/process group so timeouts reap
    // grandchildren holding stdout/stderr pipes cleanly.
    unsafe {
        command.pre_exec(|| {
            if setsid() == -1 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        });
    }

    let _exec_guard = EXEC_LOCK.read().unwrap_or_else(|e| e.into_inner());
    let mut child = match command.spawn() {
        Ok(c) => c,
        Err(e) => return encode_err(&format!("spawn failed: {e}")),
    };
    let child_pgid = child.id() as i32;

    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    let stdout_done = Arc::new(AtomicBool::new(false));
    let stderr_done = Arc::new(AtomicBool::new(false));
    let stdout_flag = Arc::clone(&stdout_done);
    let stderr_flag = Arc::clone(&stderr_done);
    let stdout_thread = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut p) = stdout_pipe {
            let _ = p.take(MAX_OUTPUT_BYTES).read_to_end(&mut buf);
        }
        stdout_flag.store(true, Ordering::Release);
        buf
    });
    let stderr_thread = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(ref mut p) = stderr_pipe {
            let _ = p.take(MAX_OUTPUT_BYTES).read_to_end(&mut buf);
        }
        stderr_flag.store(true, Ordering::Release);
        buf
    });

    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    let mut timed_out = 0u8;
    let exit_code: i32 = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status.code().unwrap_or(-1),
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = 1;
                    unsafe {
                        kill(-child_pgid, SIGKILL);
                    }
                    let _ = child.wait();
                    break -SIGKILL;
                }
                thread::sleep(Duration::from_millis(2));
            }
            Err(_) => {
                unsafe {
                    kill(-child_pgid, SIGKILL);
                }
                let _ = child.wait();
                break -1;
            }
        }
    };
    drop(_exec_guard);

    // Ensure surviving background grandchildren holding stdout/stderr pipes
    // cannot hang join() past timeout_ms, while letting properly detached
    // background daemons (with closed stdio) keep running.
    if timed_out == 1 {
        unsafe {
            kill(-child_pgid, SIGKILL);
        }
    } else {
        while !(stdout_done.load(Ordering::Acquire) && stderr_done.load(Ordering::Acquire)) {
            if Instant::now() >= deadline {
                unsafe {
                    kill(-child_pgid, SIGKILL);
                }
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }
    }

    let stdout_bytes = stdout_thread.join().unwrap_or_default();
    let stderr_bytes = stderr_thread.join().unwrap_or_default();

    let mut out = Vec::with_capacity(14 + stdout_bytes.len() + stderr_bytes.len());
    out.push(STATUS_OK);
    out.extend_from_slice(&exit_code.to_le_bytes());
    out.push(timed_out);
    out.extend_from_slice(&(stdout_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&(stderr_bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&stdout_bytes);
    out.extend_from_slice(&stderr_bytes);
    out
}

fn handle_fs_put(payload: &[u8], workspace_root: &Path) -> Vec<u8> {
    let mut pos = 0usize;
    let path_len = match read_u32_le(payload, &mut pos) {
        Ok(v) => v as usize,
        Err(e) => return encode_err(&e.to_string()),
    };
    let data_len = match read_u32_le(payload, &mut pos) {
        Ok(v) => v as usize,
        Err(e) => return encode_err(&e.to_string()),
    };
    let path_str = match read_bytes(payload, &mut pos, path_len)
        .and_then(|b| std::str::from_utf8(b).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e)))
    {
        Ok(s) => s,
        Err(e) => return encode_err(&e.to_string()),
    };
    let data = match read_bytes(payload, &mut pos, data_len) {
        Ok(d) => d,
        Err(e) => return encode_err(&e.to_string()),
    };
    let path = match resolve_confined_path(workspace_root, path_str) {
        Ok(p) => p,
        Err(e) => return encode_err(&e.to_string()),
    };
    if let Some(parent) = path.parent() {
        if let Err(e) = fs::create_dir_all(parent) {
            return encode_err(&format!("create_dir_all failed: {e}"));
        }
    }
    match fs::write(&path, data) {
        Ok(_) => vec![STATUS_OK],
        Err(e) => encode_err(&format!("write failed: {e}")),
    }
}

fn handle_fs_get(payload: &[u8], workspace_root: &Path) -> Vec<u8> {
    let mut pos = 0usize;
    let path_len = match read_u32_le(payload, &mut pos) {
        Ok(v) => v as usize,
        Err(e) => return encode_err(&e.to_string()),
    };
    let path_str = match read_bytes(payload, &mut pos, path_len)
        .and_then(|b| std::str::from_utf8(b).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e)))
    {
        Ok(s) => s,
        Err(e) => return encode_err(&e.to_string()),
    };
    let path = match resolve_confined_path(workspace_root, path_str) {
        Ok(p) => p,
        Err(e) => return encode_err(&e.to_string()),
    };
    match fs::read(&path) {
        Ok(data) => {
            if data.len() > MAX_FRAME_BYTES {
                return encode_err("file exceeds maximum frame size");
            }
            let mut out = Vec::with_capacity(5 + data.len());
            out.push(STATUS_OK);
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&data);
            out
        }
        Err(e) => encode_err(&format!("read failed: {e}")),
    }
}

fn handle_reset(workspace_root: &Path) -> Vec<u8> {
    if let Ok(entries) = fs::read_dir(workspace_root) {
        for entry in entries.flatten() {
            let p = entry.path();
            // file_type() does not follow symlinks, so a symlink to an external
            // directory is unlinked rather than traversed by remove_dir_all.
            let is_real_dir = entry.file_type().map(|ft| ft.is_dir()).unwrap_or(false);
            let _ = if is_real_dir {
                fs::remove_dir_all(&p)
            } else {
                fs::remove_file(&p)
            };
        }
    }
    reap_zombies();
    vec![STATUS_OK]
}

fn handle_tunnel(payload: &[u8]) -> Vec<u8> {
    let mut pos = 0usize;
    let port = match read_u16_le(payload, &mut pos) {
        Ok(v) => v,
        Err(e) => return encode_err(&e.to_string()),
    };
    let timeout_ms = match read_u32_le(payload, &mut pos) {
        Ok(v) => v as u64,
        Err(e) => return encode_err(&e.to_string()),
    };
    let req_len = match read_u32_le(payload, &mut pos) {
        Ok(v) => v as usize,
        Err(e) => return encode_err(&e.to_string()),
    };
    let req_bytes = match read_bytes(payload, &mut pos, req_len) {
        Ok(b) => b,
        Err(e) => return encode_err(&e.to_string()),
    };

    let sock_addr = SocketAddr::from(([127, 0, 0, 1], port));
    let dur = Duration::from_millis(timeout_ms.max(100));
    let mut tcp = match TcpStream::connect_timeout(&sock_addr, dur) {
        Ok(s) => s,
        Err(e) => return encode_err(&format!("tunnel connect to {sock_addr} failed: {e}")),
    };
    let _ = tcp.set_read_timeout(Some(dur));
    let _ = tcp.set_write_timeout(Some(dur));
    if let Err(e) = tcp.write_all(req_bytes) {
        return encode_err(&format!("tunnel write failed: {e}"));
    }
    let _ = tcp.flush();
    let mut resp_buf = Vec::new();
    if let Err(e) = tcp.take(MAX_OUTPUT_BYTES).read_to_end(&mut resp_buf) {
        let is_timeout = matches!(
            e.kind(),
            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
        );
        if resp_buf.is_empty() || !is_timeout {
            return encode_err(&format!("tunnel read failed: {e}"));
        }
    }
    let mut out = Vec::with_capacity(5 + resp_buf.len());
    out.push(STATUS_OK);
    out.extend_from_slice(&(resp_buf.len() as u32).to_le_bytes());
    out.extend_from_slice(&resp_buf);
    out
}

/// Post-snapshot restore hook: sync wall clock, mix fresh entropy, reap zombies.
fn handle_wakeup(payload: &[u8]) -> Vec<u8> {
    let mut pos = 0usize;
    let unix_epoch_ms = match read_u64_le(payload, &mut pos) {
        Ok(v) => v,
        Err(e) => return encode_err(&e.to_string()),
    };
    let entropy_len = match read_u32_le(payload, &mut pos) {
        Ok(v) => v as usize,
        Err(e) => return encode_err(&e.to_string()),
    };
    let entropy = match read_bytes(payload, &mut pos, entropy_len) {
        Ok(b) => b,
        Err(e) => return encode_err(&e.to_string()),
    };

    let mut clock_synced = 0u8;
    if unix_epoch_ms > 0 {
        let ts = Timespec {
            tv_sec: (unix_epoch_ms / 1000) as i64,
            tv_nsec: ((unix_epoch_ms % 1000) * 1_000_000) as i64,
        };
        if unsafe { clock_settime(CLOCK_REALTIME, &ts as *const Timespec) } == 0 {
            clock_synced = 1;
        }
    }

    let mut entropy_mixed = 0u8;
    if !entropy.is_empty() {
        if let Ok(mut f) = OpenOptions::new().write(true).open("/dev/urandom") {
            if f.write_all(entropy).is_ok() {
                entropy_mixed = 1;
            }
        }
    }

    reap_zombies();
    let pid = unsafe { getpid() } as u32;
    let mut out = Vec::with_capacity(7);
    out.push(STATUS_OK);
    out.push(clock_synced);
    out.push(entropy_mixed);
    out.extend_from_slice(&pid.to_le_bytes());
    out
}

fn handle_connection<S: Read + Write>(mut stream: S, workspace_root: PathBuf) {
    let mut len_buf = [0u8; 4];
    loop {
        if stream.read_exact(&mut len_buf).is_err() {
            break;
        }
        let body_len = u32::from_le_bytes(len_buf) as usize;
        if body_len == 0 || body_len > MAX_FRAME_BYTES {
            let _ = send_frame(
                &mut stream,
                &encode_err(&format!("invalid frame size {body_len}")),
            );
            break;
        }
        let mut body = vec![0u8; body_len];
        if stream.read_exact(&mut body).is_err() {
            break;
        }
        let opcode = body[0];
        let payload = &body[1..];
        let resp = match opcode {
            OP_HEALTH => vec![STATUS_OK],
            OP_EXEC => handle_exec(payload, &workspace_root),
            OP_FS_PUT => handle_fs_put(payload, &workspace_root),
            OP_FS_GET => handle_fs_get(payload, &workspace_root),
            OP_RESET => handle_reset(&workspace_root),
            OP_TUNNEL => handle_tunnel(payload),
            OP_WAKEUP => handle_wakeup(payload),
            OP_SHUTDOWN => {
                SHUTDOWN.store(true, Ordering::SeqCst);
                let _ = send_frame(&mut stream, &[STATUS_OK]);
                break;
            }
            other => encode_err(&format!("unknown opcode {other}")),
        };
        if send_frame(&mut stream, &resp).is_err() {
            break;
        }
    }
}

fn set_cloexec(fd: i32) {
    unsafe {
        let flags = fcntl(fd, F_GETFD);
        if flags >= 0 {
            fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
        }
    }
}

fn clear_nonblock(fd: i32) {
    unsafe {
        let flags = fcntl(fd, F_GETFL);
        if flags >= 0 {
            fcntl(fd, F_SETFL, flags & !O_NONBLOCK);
        }
    }
}

fn serve_vsock(port: u32, workspace_root: PathBuf) {
    let mut fd = unsafe { socket(AF_VSOCK, SOCK_STREAM | SOCK_CLOEXEC, 0) };
    if fd < 0 {
        fd = unsafe { socket(AF_VSOCK, SOCK_STREAM, 0) };
        if fd >= 0 {
            set_cloexec(fd);
        }
    }
    if fd < 0 {
        eprintln!(
            "Failed to create AF_VSOCK socket: {}",
            io::Error::last_os_error()
        );
        std::process::exit(1);
    }
    let addr = SockaddrVm {
        svm_family: AF_VSOCK as u16,
        svm_reserved1: 0,
        svm_port: port,
        svm_cid: VMADDR_CID_ANY,
        svm_flags: 0,
        svm_zero: [0u8; 3],
    };
    if unsafe {
        bind(
            fd,
            &addr as *const SockaddrVm,
            std::mem::size_of::<SockaddrVm>() as u32,
        )
    } < 0
    {
        eprintln!(
            "Failed to bind AF_VSOCK port {port}: {}",
            io::Error::last_os_error()
        );
        unsafe { close(fd) };
        std::process::exit(1);
    }
    if unsafe { listen(fd, 64) } < 0 {
        eprintln!(
            "Failed to listen on AF_VSOCK port {port}: {}",
            io::Error::last_os_error()
        );
        unsafe { close(fd) };
        std::process::exit(1);
    }
    unsafe {
        let flags = fcntl(fd, F_GETFL);
        if flags >= 0 {
            fcntl(fd, F_SETFL, flags | O_NONBLOCK);
        }
    }

    while !SHUTDOWN.load(Ordering::SeqCst) {
        reap_zombies();
        let mut peer = SockaddrVm {
            svm_family: 0,
            svm_reserved1: 0,
            svm_port: 0,
            svm_cid: 0,
            svm_flags: 0,
            svm_zero: [0u8; 3],
        };
        let mut peer_len = std::mem::size_of::<SockaddrVm>() as u32;
        let client_fd = unsafe { accept(fd, &mut peer as *mut SockaddrVm, &mut peer_len) };
        if client_fd >= 0 {
            set_cloexec(client_fd);
            clear_nonblock(client_fd);
            let stream = unsafe { File::from_raw_fd(client_fd) };
            let ws = workspace_root.clone();
            thread::spawn(move || handle_connection(stream, ws));
        } else {
            let err = io::Error::last_os_error();
            match err.kind() {
                io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(5)),
                io::ErrorKind::Interrupted | io::ErrorKind::ConnectionAborted => continue,
                _ => break,
            }
        }
    }
    reap_zombies();
    unsafe { close(fd) };
}

fn main() {
    unsafe {
        signal(SIGTERM, handle_sigterm);
    }
    let args: Vec<String> = env::args().collect();
    let mut uds_path: Option<String> = None;
    let mut vsock_port: Option<u32> = None;
    let mut workspace = String::from("/workspace");
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--uds" && i + 1 < args.len() {
            uds_path = Some(args[i + 1].clone());
            i += 2;
        } else if args[i] == "--vsock" && i + 1 < args.len() {
            match args[i + 1].parse::<u32>() {
                Ok(p) if p > 0 => vsock_port = Some(p),
                _ => {
                    eprintln!("Invalid --vsock port: '{}'", args[i + 1]);
                    std::process::exit(2);
                }
            }
            i += 2;
        } else if args[i] == "--workspace" && i + 1 < args.len() {
            workspace = args[i + 1].clone();
            i += 2;
        } else {
            i += 1;
        }
    }
    let workspace_root = PathBuf::from(&workspace);
    let _ = fs::create_dir_all(&workspace_root);

    if let Some(port) = vsock_port {
        serve_vsock(port, workspace_root);
        return;
    }

    let uds = uds_path.unwrap_or_else(|| {
        eprintln!(
            "Usage: rlinf-envd (--uds <socket_path> | --vsock <port>) [--workspace <dir>]"
        );
        std::process::exit(2);
    });

    let sock_path = Path::new(&uds);
    if sock_path.exists() {
        let _ = fs::remove_file(sock_path);
    }
    if let Some(parent) = sock_path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let listener = UnixListener::bind(sock_path).unwrap_or_else(|e| {
        eprintln!("Failed to bind UDS {uds}: {e}");
        std::process::exit(1);
    });
    let _ = listener.set_nonblocking(true);

    while !SHUTDOWN.load(Ordering::SeqCst) {
        reap_zombies();
        match listener.accept() {
            Ok((stream, _)) => {
                let _ = stream.set_nonblocking(false);
                let ws = workspace_root.clone();
                thread::spawn(move || handle_connection(stream, ws));
            }
            Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(5));
            }
            Err(ref e)
                if matches!(
                    e.kind(),
                    io::ErrorKind::Interrupted | io::ErrorKind::ConnectionAborted
                ) =>
            {
                continue;
            }
            Err(_) => break,
        }
    }
    reap_zombies();
    let _ = fs::remove_file(sock_path);
}
