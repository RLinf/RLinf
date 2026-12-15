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
use std::fs;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::io::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::os::unix::process::{CommandExt, ExitStatusExt};
use std::path::{Component, Path, PathBuf};
use std::process::{ChildStderr, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::RwLock;
use std::thread;
use std::time::{Duration, Instant};

const OP_HEALTH: u8 = 0x01;
const OP_EXEC: u8 = 0x02;
const OP_FS_PUT: u8 = 0x03;
const OP_FS_GET: u8 = 0x04;
const OP_RESET: u8 = 0x05;
const OP_SHUTDOWN: u8 = 0x06;
const OP_TUNNEL: u8 = 0x07;

const STATUS_OK: u8 = 0x00;
const STATUS_ERR: u8 = 0x01;

const MAX_FRAME_BYTES: usize = 64 * 1024 * 1024;
const MAX_OUTPUT_BYTES: u64 = 16 * 1024 * 1024;

const SIGTERM: i32 = 15;
const SIGKILL: i32 = 9;
const WNOHANG: i32 = 1;
const POLLIN: i16 = 0x0001;

#[repr(C)]
struct PollFd {
    fd: i32,
    events: i16,
    revents: i16,
}

static SHUTDOWN: AtomicBool = AtomicBool::new(false);
// Held in read mode while any `handle_exec` owns a live `Child` so background
// PID-1 zombie reaping (`waitpid(-1)`) cannot steal its exit status.
static EXEC_LOCK: RwLock<()> = RwLock::new(());

extern "C" {
    fn setsid() -> i32;
    fn kill(pid: i32, sig: i32) -> i32;
    fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
    fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
    fn poll(fds: *mut PollFd, nfds: usize, timeout: i32) -> i32;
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

fn send_frame(stream: &mut UnixStream, body: &[u8]) -> io::Result<()> {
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

fn drain_exec_pipes(
    stdout_pipe: &mut Option<ChildStdout>,
    stderr_pipe: &mut Option<ChildStderr>,
    stdout_bytes: &mut Vec<u8>,
    stderr_bytes: &mut Vec<u8>,
    timeout_ms: i32,
) -> bool {
    let mut pfds = [
        PollFd {
            fd: -1,
            events: POLLIN,
            revents: 0,
        },
        PollFd {
            fd: -1,
            events: POLLIN,
            revents: 0,
        },
    ];
    let mut is_stdout = [false; 2];
    let mut nfds = 0usize;
    if let Some(ref p) = stdout_pipe {
        pfds[nfds].fd = p.as_raw_fd();
        is_stdout[nfds] = true;
        nfds += 1;
    }
    if let Some(ref p) = stderr_pipe {
        pfds[nfds].fd = p.as_raw_fd();
        is_stdout[nfds] = false;
        nfds += 1;
    }
    if nfds == 0 {
        return false;
    }
    let rc = unsafe { poll(pfds.as_mut_ptr(), nfds, timeout_ms) };
    if rc <= 0 {
        return false;
    }
    let max_out = MAX_OUTPUT_BYTES as usize;
    let mut chunk = [0u8; 8192];
    let mut progressed = false;
    for idx in 0..nfds {
        if pfds[idx].revents == 0 {
            continue;
        }
        if is_stdout[idx] {
            if let Some(ref mut p) = stdout_pipe {
                match p.read(&mut chunk) {
                    Ok(0) => {
                        *stdout_pipe = None;
                        progressed = true;
                    }
                    Ok(n) => {
                        let rem = max_out.saturating_sub(stdout_bytes.len());
                        if rem > 0 {
                            stdout_bytes.extend_from_slice(&chunk[..n.min(rem)]);
                        }
                        progressed = true;
                    }
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                    Err(_) => {
                        *stdout_pipe = None;
                        progressed = true;
                    }
                }
            }
        } else if let Some(ref mut p) = stderr_pipe {
            match p.read(&mut chunk) {
                Ok(0) => {
                    *stderr_pipe = None;
                    progressed = true;
                }
                Ok(n) => {
                    let rem = max_out.saturating_sub(stderr_bytes.len());
                    if rem > 0 {
                        stderr_bytes.extend_from_slice(&chunk[..n.min(rem)]);
                    }
                    progressed = true;
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => {
                    *stderr_pipe = None;
                    progressed = true;
                }
            }
        }
    }
    progressed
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

    let mut extra_envs: Vec<(&str, &str)> = Vec::new();
    if pos < payload.len() {
        let env_count = match read_u32_le(payload, &mut pos) {
            Ok(v) => v as usize,
            Err(e) => return encode_err(&e.to_string()),
        };
        extra_envs.reserve(env_count.min(256));
        for _ in 0..env_count {
            let k_len = match read_u32_le(payload, &mut pos) {
                Ok(v) => v as usize,
                Err(e) => return encode_err(&e.to_string()),
            };
            let v_len = match read_u32_le(payload, &mut pos) {
                Ok(v) => v as usize,
                Err(e) => return encode_err(&e.to_string()),
            };
            let k_str = match read_bytes(payload, &mut pos, k_len)
                .and_then(|b| std::str::from_utf8(b).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e)))
            {
                Ok(s) => s,
                Err(e) => return encode_err(&e.to_string()),
            };
            let v_str = match read_bytes(payload, &mut pos, v_len)
                .and_then(|b| std::str::from_utf8(b).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e)))
            {
                Ok(s) => s,
                Err(e) => return encode_err(&e.to_string()),
            };
            extra_envs.push((k_str, v_str));
        }
    }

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
    for (k, v) in extra_envs {
        command.env(k, v);
    }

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

    let mut exec_guard = Some(EXEC_LOCK.read().unwrap_or_else(|e| e.into_inner()));
    let mut child = match command.spawn() {
        Ok(c) => c,
        Err(e) => return encode_err(&format!("spawn failed: {e}")),
    };
    let child_pgid = child.id() as i32;

    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    let mut stdout_bytes = Vec::new();
    let mut stderr_bytes = Vec::new();

    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    let mut timed_out = 0u8;
    let mut exit_code: Option<i32> = None;

    loop {
        if exit_code.is_none() {
            match child.try_wait() {
                Ok(Some(status)) => {
                    exit_code = Some(
                        status
                            .code()
                            .or_else(|| status.signal().map(|s| -s))
                            .unwrap_or(-1),
                    );
                    exec_guard.take();
                }
                Ok(None) => {}
                Err(_) => {
                    unsafe {
                        kill(-child_pgid, SIGKILL);
                    }
                    let _ = child.wait();
                    exit_code = Some(-1);
                    exec_guard.take();
                }
            }
        }
        if exit_code.is_some() && stdout_pipe.is_none() && stderr_pipe.is_none() {
            break;
        }
        let now = Instant::now();
        if now >= deadline {
            if exit_code.is_none() {
                timed_out = 1;
                unsafe {
                    kill(-child_pgid, SIGKILL);
                }
                let _ = child.wait();
                exit_code = Some(-SIGKILL);
                exec_guard.take();
            } else {
                // Reap same-PGID grandchildren still holding stdout/stderr; detached
                // setsid grandchildren are abandoned by dropping our pipe ends below.
                unsafe {
                    kill(-child_pgid, SIGKILL);
                }
            }
            for _ in 0..8 {
                if !drain_exec_pipes(
                    &mut stdout_pipe,
                    &mut stderr_pipe,
                    &mut stdout_bytes,
                    &mut stderr_bytes,
                    0,
                ) {
                    break;
                }
            }
            break;
        }
        let rem_ms = deadline.saturating_duration_since(now).as_millis();
        let slice_ms = if exit_code.is_none() {
            rem_ms.min(5).max(1) as i32
        } else {
            rem_ms.min(20).max(1) as i32
        };
        if stdout_pipe.is_some() || stderr_pipe.is_some() {
            drain_exec_pipes(
                &mut stdout_pipe,
                &mut stderr_pipe,
                &mut stdout_bytes,
                &mut stderr_bytes,
                slice_ms,
            );
        } else {
            thread::sleep(Duration::from_millis(slice_ms as u64));
        }
    }
    drop(stdout_pipe);
    drop(stderr_pipe);
    let exit_code = exit_code.unwrap_or(-1);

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
    let max_payload = MAX_FRAME_BYTES.saturating_sub(5);
    let meta = match fs::metadata(&path) {
        Ok(m) => m,
        Err(e) => return encode_err(&format!("read failed: {e}")),
    };
    if !meta.is_file() {
        return encode_err("read failed: target is not a regular file");
    }
    if meta.len() > max_payload as u64 {
        return encode_err("file exceeds maximum frame size");
    }
    let file = match fs::File::open(&path) {
        Ok(f) => f,
        Err(e) => return encode_err(&format!("read failed: {e}")),
    };
    let mut data = Vec::with_capacity(meta.len() as usize);
    if let Err(e) = file.take((max_payload + 1) as u64).read_to_end(&mut data) {
        return encode_err(&format!("read failed: {e}"));
    }
    if data.len() > max_payload {
        return encode_err("file exceeds maximum frame size");
    }
    let mut out = Vec::with_capacity(5 + data.len());
    out.push(STATUS_OK);
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&data);
    out
}

fn remove_tree_force(path: &Path) -> io::Result<()> {
    // Use symlink_metadata so symlinks to external read-only directories are
    // unlinked directly without ever chmodding or traversing their targets.
    let meta = fs::symlink_metadata(path)?;
    if !meta.file_type().is_dir() {
        return fs::remove_file(path);
    }
    let mode = meta.permissions().mode();
    if mode & 0o700 != 0o700 {
        let mut perms = meta.permissions();
        perms.set_mode(mode | 0o700);
        let _ = fs::set_permissions(path, perms);
    }
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        remove_tree_force(&entry.path())?;
    }
    fs::remove_dir(path)
}

fn handle_reset(workspace_root: &Path) -> Vec<u8> {
    if let Ok(meta) = fs::symlink_metadata(workspace_root) {
        let mode = meta.permissions().mode();
        if meta.file_type().is_dir() && mode & 0o700 != 0o700 {
            let mut perms = meta.permissions();
            perms.set_mode(mode | 0o700);
            let _ = fs::set_permissions(workspace_root, perms);
        }
    }
    let entries = match fs::read_dir(workspace_root) {
        Ok(rd) => rd,
        Err(e) => return encode_err(&format!("reset read_dir failed: {e}")),
    };
    let mut first_err: Option<io::Error> = None;
    for entry_res in entries {
        match entry_res {
            Ok(entry) => {
                if let Err(e) = remove_tree_force(&entry.path()) {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
            }
            Err(e) => {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
    }
    reap_zombies();
    if let Some(e) = first_err {
        return encode_err(&format!("reset remove failed: {e}"));
    }
    vec![STATUS_OK]
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn chunked_body_complete(body: &[u8]) -> bool {
    let mut pos = 0usize;
    loop {
        let Some(rel) = find_subslice(&body[pos..], b"\r\n") else {
            return false;
        };
        let line = &body[pos..pos + rel];
        let size_part = match line.iter().position(|&b| b == b';') {
            Some(semi) => &line[..semi],
            None => line,
        };
        let Ok(size_str) = std::str::from_utf8(size_part) else {
            return false;
        };
        let Ok(chunk_size) = usize::from_str_radix(size_str.trim(), 16) else {
            return false;
        };
        pos += rel + 2;
        if chunk_size == 0 {
            // Final chunk is terminated either by an empty trailer (`\r\n`) or
            // by trailer headers ending with `\r\n\r\n`.
            let rem = &body[pos..];
            return rem.starts_with(b"\r\n") || find_subslice(rem, b"\r\n\r\n").is_some();
        }
        let Some(next_pos) = pos.checked_add(chunk_size).and_then(|p| p.checked_add(2)) else {
            return false;
        };
        if next_pos > body.len() {
            return false;
        }
        pos = next_pos;
    }
}

/// Detect complete HTTP/1.x responses so keep-alive servers do not stall `handle_tunnel`.
fn http_response_complete(buf: &[u8]) -> bool {
    if !buf.starts_with(b"HTTP/1.") {
        return false;
    }
    let Some(hdr_end) = find_subslice(buf, b"\r\n\r\n") else {
        return false;
    };
    let head = &buf[..hdr_end];
    let body = &buf[hdr_end + 4..];
    let Ok(head_str) = std::str::from_utf8(head) else {
        return false;
    };
    let mut lines = head_str.split("\r\n");
    let Some(status_line) = lines.next() else {
        return false;
    };
    if let Some(code_str) = status_line.split_whitespace().nth(1) {
        if let Ok(code) = code_str.parse::<u16>() {
            if (100..200).contains(&code) || code == 204 || code == 304 {
                return true;
            }
        }
    }
    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            let name_trim = name.trim();
            let val_trim = value.trim();
            if name_trim.eq_ignore_ascii_case("transfer-encoding")
                && val_trim.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            } else if name_trim.eq_ignore_ascii_case("content-length") {
                if let Ok(n) = val_trim.parse::<usize>() {
                    content_length = Some(n);
                }
            }
        }
    }
    if is_chunked {
        return chunked_body_complete(body);
    }
    if let Some(len) = content_length {
        return body.len() >= len;
    }
    false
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
    let deadline = Instant::now() + dur;
    let mut tcp = match TcpStream::connect_timeout(&sock_addr, dur) {
        Ok(s) => s,
        Err(e) => return encode_err(&format!("tunnel connect to {sock_addr} failed: {e}")),
    };
    let rem_write = deadline.saturating_duration_since(Instant::now());
    if rem_write.is_zero() {
        return encode_err("tunnel write timed out");
    }
    let _ = tcp.set_write_timeout(Some(rem_write));
    if let Err(e) = tcp.write_all(req_bytes) {
        return encode_err(&format!("tunnel write failed: {e}"));
    }
    let _ = tcp.flush();
    let mut resp_buf = Vec::new();
    let mut chunk = [0u8; 8192];
    let max_bytes = MAX_OUTPUT_BYTES as usize;
    loop {
        if resp_buf.len() >= max_bytes {
            break;
        }
        let rem = deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() {
            if resp_buf.is_empty() {
                return encode_err("tunnel read timed out");
            }
            break;
        }
        let _ = tcp.set_read_timeout(Some(rem));
        let to_read = chunk.len().min(max_bytes - resp_buf.len());
        match tcp.read(&mut chunk[..to_read]) {
            Ok(0) => break,
            Ok(n) => {
                resp_buf.extend_from_slice(&chunk[..n]);
                if http_response_complete(&resp_buf) {
                    break;
                }
            }
            Err(e) => {
                if e.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                let is_timeout = matches!(
                    e.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                );
                if resp_buf.is_empty() || !is_timeout {
                    return encode_err(&format!("tunnel read failed: {e}"));
                }
                break;
            }
        }
    }
    let mut out = Vec::with_capacity(5 + resp_buf.len());
    out.push(STATUS_OK);
    out.extend_from_slice(&(resp_buf.len() as u32).to_le_bytes());
    out.extend_from_slice(&resp_buf);
    out
}

fn handle_connection(mut stream: UnixStream, workspace_root: PathBuf) {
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

fn main() {
    unsafe {
        signal(SIGTERM, handle_sigterm);
    }
    let args: Vec<String> = env::args().collect();
    let mut uds_path: Option<String> = None;
    let mut workspace = String::from("/workspace");
    let mut i = 1;
    while i < args.len() {
        if args[i] == "--uds" && i + 1 < args.len() {
            uds_path = Some(args[i + 1].clone());
            i += 2;
        } else if args[i] == "--workspace" && i + 1 < args.len() {
            workspace = args[i + 1].clone();
            i += 2;
        } else {
            i += 1;
        }
    }
    let uds = uds_path.unwrap_or_else(|| {
        eprintln!("Usage: rlinf-envd --uds <socket_path> [--workspace <dir>]");
        std::process::exit(2);
    });
    let workspace_root = PathBuf::from(&workspace);
    let _ = fs::create_dir_all(&workspace_root);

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
    // Allow host processes under a different UID (inside a 0o700 host-owned
    // parent dir) to connect when the container runs as a non-root USER.
    let _ = fs::set_permissions(sock_path, fs::Permissions::from_mode(0o666));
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
            Err(_) => break,
        }
    }
    reap_zombies();
    let _ = fs::remove_file(sock_path);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_http_response_complete_framing() {
        assert!(http_response_complete(
            b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\npong"
        ));
        assert!(!http_response_complete(
            b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\npo"
        ));
        assert!(http_response_complete(
            b"HTTP/1.1 204 No Content\r\n\r\n"
        ));
        assert!(http_response_complete(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\npong\r\n0\r\n\r\n"
        ));
        assert!(!http_response_complete(
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n4\r\npong\r\n"
        ));
        assert!(!http_response_complete(b"RAW-TCP-PAYLOAD\r\n\r\n"));
    }
}
