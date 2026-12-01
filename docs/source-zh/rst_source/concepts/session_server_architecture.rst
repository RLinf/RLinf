Session Server 架构
===================

在 RLinf 中，session server 是多轮轨迹的统一数据面：它通过 HTTP（\ ``/generate`` 与 OpenAI 兼容的 ``/v1/chat/completions``\ ）代理 SGLang Server，将同组轨迹固定路由到同一个服务实例以复用前缀 KV Cache，并把大体积轨迹数据保存在 rollout 节点本地，不经主节点中转。

session server 数据面与调度方式、placement 相互独立，同步或共置（collocated）Runner 同样可以复用这套 HTTP 代理与本地 Payload Channel。内置配置（\ ``session_server.enable: true``\ ）当前接入分离式异步 Runner（\ ``runner.async_mode: true``\ ）与 Megatron Actor，用于多轮文本与工具调用 Agent 训练，下文即按这一端到端流程展开；如需接入其他 Actor 后端、有状态环境或同步/自定义 Runner，请参阅 :ref:`在其他 Runner 中复用数据面 <session-server-custom-runner>`。

端到端架构
----------

在 RLinf 内置的异步配置下，Actor 与 Rollout 放置在互不重叠的 GPU 上，Actor 更新权重期间采样持续运行。主节点与 Actor 节点负责调度与参数更新（控制面与训练）；rollout 节点负责推理生成、多轮任务交互与轨迹本地暂存（采样与数据面）。

.. raw:: html

   <div style="margin: 1.25rem 0;">
     <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 790" width="100%" role="img" aria-label="RLinf 统一 session server 训练架构：控制面 Rollout Buffer、rollout 采样与数据面，以及 Actor 训练与权重同步" style="display:block;width:100%;max-width:1200px;height:auto;margin:0 auto;font-family:-apple-system,BlinkMacSystemFont,'PingFang SC','Hiragino Sans GB','Microsoft YaHei','Segoe UI',Roboto,Helvetica,Arial,sans-serif;">
       <defs>
         <marker id="ss-flow-zh-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">
           <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#2563eb"/>
         </marker>
         <marker id="ss-flow-zh-violet" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">
           <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#7c3aed"/>
         </marker>
         <marker id="ss-flow-zh-orange" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">
           <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#ea580c"/>
         </marker>
         <marker id="ss-flow-zh-slate" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
           <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#64748b"/>
         </marker>
       </defs>

       <!-- 白底画布，保证浅色与深色主题下清晰可读 -->
       <rect x="8" y="8" width="1184" height="774" rx="16" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>

       <!-- Header -->
       <text x="34" y="40" font-size="19" font-weight="700" fill="#0f172a">使用 Session Server 的训练流程</text>
       <text x="34" y="62" font-size="12" fill="#64748b">多轮 Agent 与有状态工具工作流共用一套控制面与数据面底座</text>

       <!-- Legend -->
       <g transform="translate(698, 34)">
         <line x1="0" y1="6" x2="24" y2="6" stroke="#2563eb" stroke-width="2.4" marker-end="url(#ss-flow-zh-blue)"/>
         <text x="32" y="10" font-size="11.5" fill="#334155">控制面 / 元数据</text>

         <line x1="138" y1="6" x2="162" y2="6" stroke="#7c3aed" stroke-width="2.4" marker-end="url(#ss-flow-zh-violet)"/>
         <text x="170" y="10" font-size="11.5" fill="#334155">Agent 多轮闭环 / 推理</text>

         <line x1="312" y1="6" x2="336" y2="6" stroke="#ea580c" stroke-width="2.4" marker-end="url(#ss-flow-zh-orange)"/>
         <text x="344" y="10" font-size="11.5" fill="#334155">有效数据 / 权重同步</text>
       </g>

       <!-- ==================== TOP BAR: 异步 Runner ==================== -->
       <rect x="34" y="80" width="1132" height="44" rx="10" fill="#0f172a"/>
       <text x="54" y="107" font-size="13.5" font-weight="700" fill="#ffffff">异步 Runner</text>
       <line x1="154" y1="92" x2="154" y2="112" stroke="#334155" stroke-width="1.2"/>
       <text x="170" y="106" font-size="12" fill="#cbd5e1">主进程全局编排 · 启动各 Worker 组 · 驱动训练步与跨节点权重版本同步</text>
       <rect x="944" y="90" width="204" height="24" rx="12" fill="#1e293b" stroke="#475569" stroke-width="1"/>
       <text x="1046" y="106" text-anchor="middle" font-size="11" font-weight="600" fill="#e2e8f0">内置接线：分离式异步</text>

       <!-- Runner launch indicators -->
       <line x1="310" y1="124" x2="310" y2="146" stroke="#64748b" stroke-width="1.5" stroke-dasharray="3 3" marker-end="url(#ss-flow-zh-slate)"/>
       <line x1="652" y1="124" x2="652" y2="146" stroke="#64748b" stroke-width="1.5" stroke-dasharray="3 3" marker-end="url(#ss-flow-zh-slate)"/>
       <line x1="1008" y1="124" x2="1008" y2="146" stroke="#64748b" stroke-width="1.5" stroke-dasharray="3 3" marker-end="url(#ss-flow-zh-slate)"/>

       <!-- ==================== BAND 1: CONTROL PLANE (Rollout Buffer) ==================== -->
       <rect x="118" y="150" width="1048" height="90" rx="12" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.4"/>
       <rect x="118" y="150" width="7" height="90" rx="3.5" fill="#2563eb"/>
       <text x="140" y="172" font-size="12.5" font-weight="700" fill="#1d4ed8">控制面 · Rollout Buffer（主节点 CPU）</text>

       <rect x="766" y="156" width="382" height="22" rx="11" fill="#dbeafe" stroke="#60a5fa" stroke-width="1"/>
       <text x="957" y="171" text-anchor="middle" font-size="11" font-weight="600" fill="#1e40af">仅流转轻量元数据与 payload 引用，不搬运大体积轨迹</text>

       <g>
         <rect x="140" y="184" width="214" height="44" rx="8" fill="#ffffff" stroke="#bfdbfe" stroke-width="1.2"/>
         <text x="247" y="202" text-anchor="middle" font-size="12" font-weight="700" fill="#1e3a8a">任务数据集</text>
         <text x="247" y="219" text-anchor="middle" font-size="10.8" fill="#64748b">读取 prompt、任务与初始状态</text>
       </g>
       <line x1="354" y1="206" x2="378" y2="206" stroke="#2563eb" stroke-width="1.8" marker-end="url(#ss-flow-zh-blue)"/>

       <g>
         <rect x="382" y="184" width="234" height="44" rx="8" fill="#ffffff" stroke="#bfdbfe" stroke-width="1.2"/>
         <text x="499" y="202" text-anchor="middle" font-size="12" font-weight="700" fill="#1e3a8a">准入上限控制</text>
         <text x="499" y="219" text-anchor="middle" font-size="10.8" fill="#64748b">限制在途与缓冲组数</text>
       </g>
       <line x1="616" y1="206" x2="640" y2="206" stroke="#2563eb" stroke-width="1.8" marker-end="url(#ss-flow-zh-blue)"/>

       <g>
         <rect x="644" y="184" width="234" height="44" rx="8" fill="#ffffff" stroke="#bfdbfe" stroke-width="1.2"/>
         <text x="761" y="202" text-anchor="middle" font-size="12" font-weight="700" fill="#1e3a8a">组过滤</text>
         <text x="761" y="219" text-anchor="middle" font-size="10.8" fill="#64748b">提前丢弃同奖励无效组</text>
       </g>
       <line x1="878" y1="206" x2="902" y2="206" stroke="#2563eb" stroke-width="1.8" marker-end="url(#ss-flow-zh-blue)"/>

       <g>
         <rect x="906" y="184" width="242" height="44" rx="8" fill="#ffffff" stroke="#bfdbfe" stroke-width="1.2"/>
         <text x="1027" y="202" text-anchor="middle" font-size="12" font-weight="700" fill="#1e3a8a">过期控制与组批</text>
         <text x="1027" y="219" text-anchor="middle" font-size="10.8" fill="#64748b">控制 policy 延迟，交付训练批次</text>
       </g>

       <!-- ==================== BAND 2: ROLLOUT & DATA PLANE ==================== -->
       <rect x="118" y="286" width="1048" height="276" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4"/>
       <rect x="118" y="286" width="7" height="276" rx="3.5" fill="#7c3aed"/>
       <text x="140" y="308" font-size="12.5" font-weight="700" fill="#5b21b6">采样与数据面</text>

       <!-- LEFT HERO: Agent Loop (任务专属) -->
       <g>
         <rect x="143" y="328" width="374" height="224" rx="12" fill="#6d28d9" fill-opacity="0.08"/>
         <rect x="140" y="324" width="374" height="224" rx="12" fill="#ffffff" stroke="#7c3aed" stroke-width="2.5"/>
         <path d="M 140 336 Q 140 324 152 324 L 502 324 Q 514 324 514 336 L 514 364 L 140 364 Z" fill="#6d28d9"/>
         <text x="156" y="349" font-size="13.5" font-weight="700" fill="#ffffff">Agent Loop</text>
         <rect x="380" y="333" width="122" height="22" rx="11" fill="#4c1d95"/>
         <text x="441" y="348" text-anchor="middle" font-size="10.5" font-weight="700" fill="#ede9fe">任务专属代码</text>

         <!-- 3-step cycle -->
         <rect x="154" y="376" width="102" height="60" rx="8" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.2"/>
         <text x="205" y="399" text-anchor="middle" font-size="11.5" font-weight="700" fill="#4c1d95">输入 / 状态</text>
         <text x="205" y="419" text-anchor="middle" font-size="10.3" fill="#475569">任务上下文</text>

         <line x1="256" y1="406" x2="272" y2="406" stroke="#7c3aed" stroke-width="1.8" marker-end="url(#ss-flow-zh-violet)"/>

         <rect x="276" y="376" width="102" height="60" rx="8" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.2"/>
         <text x="327" y="399" text-anchor="middle" font-size="11.5" font-weight="700" fill="#4c1d95">模型生成</text>
         <text x="327" y="419" text-anchor="middle" font-size="10.3" fill="#475569">token / OpenAI</text>

         <line x1="378" y1="406" x2="394" y2="406" stroke="#7c3aed" stroke-width="1.8" marker-end="url(#ss-flow-zh-violet)"/>

         <rect x="398" y="376" width="102" height="60" rx="8" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.2"/>
         <text x="449" y="399" text-anchor="middle" font-size="11.5" font-weight="700" fill="#4c1d95">工具 / 打分</text>
         <text x="449" y="419" text-anchor="middle" font-size="10.3" fill="#475569">执行并结算</text>

         <!-- Loop arrows -->
         <line x1="449" y1="436" x2="449" y2="466" stroke="#7c3aed" stroke-width="2" marker-end="url(#ss-flow-zh-violet)"/>
         <text x="438" y="455" text-anchor="end" font-size="10.2" font-weight="600" fill="#6d28d9">工具 / 环境调用</text>

         <line x1="205" y1="468" x2="205" y2="440" stroke="#7c3aed" stroke-width="2" stroke-dasharray="4 3" marker-end="url(#ss-flow-zh-violet)"/>
         <text x="216" y="455" text-anchor="start" font-size="10.2" font-weight="600" fill="#6d28d9">返回结果 / 新状态</text>

         <!-- Docked Tool / Env Worker -->
         <rect x="154" y="470" width="346" height="64" rx="8" fill="#faf5ff" stroke="#7c3aed" stroke-width="1.6" stroke-dasharray="5 3"/>
         <text x="168" y="492" font-size="12" font-weight="700" fill="#4c1d95">Tool / Env Worker（可选 · 任务专属）</text>
         <text x="168" y="510" font-size="10.6" fill="#334155">外部检索、代码沙箱或有状态环境</text>
         <text x="168" y="526" font-size="10.2" fill="#6d28d9">独立进程执行，不阻塞推理循环</text>
       </g>

       <!-- CENTER BRIDGE: Session Server -->
       <g>
         <rect x="588" y="324" width="236" height="224" rx="10" fill="#ffffff" stroke="#0d9488" stroke-width="1.8"/>
         <path d="M 588 334 Q 588 324 598 324 L 814 324 Q 824 324 824 334 L 824 360 L 588 360 Z" fill="#f0fdfa"/>
         <line x1="588" y1="360" x2="824" y2="360" stroke="#99f6e4" stroke-width="1.2"/>
         <text x="602" y="347" font-size="13" font-weight="700" fill="#0f766e">Session Server</text>
         <text x="812" y="346" text-anchor="end" font-size="10.5" font-weight="600" fill="#0d9488">会话与录制</text>

         <text x="602" y="382" font-size="11" fill="#334155">• 提供 /generate 与 /v1/chat</text>
         <text x="602" y="404" font-size="11" fill="#334155">• 记录 token、logprob 与版本 v</text>
         <text x="602" y="426" font-size="11" fill="#334155">• 先回复 Agent，再后台写数据</text>
         <text x="602" y="448" font-size="11" fill="#334155">• 仅向 Buffer 上报轻量元数据</text>

         <rect x="600" y="464" width="212" height="72" rx="8" fill="#fffbeb" stroke="#f59e0b" stroke-width="1.5"/>
         <text x="612" y="486" font-size="11.8" font-weight="700" fill="#92400e">Payload Channel（本地）</text>
         <text x="612" y="506" font-size="10.5" fill="#78350f">轮次轨迹留在 rollout 节点</text>
         <text x="612" y="524" font-size="10.5" fill="#78350f">被过滤组原地释放内存</text>
       </g>

       <!-- RIGHT COMPUTE: SGLang Router + SGLang Server -->
       <g>
         <rect x="908" y="324" width="240" height="64" rx="9" fill="#ffffff" stroke="#64748b" stroke-width="1.5"/>
         <text x="922" y="346" font-size="12.5" font-weight="700" fill="#334155">SGLang Router</text>
         <text x="922" y="363" font-size="10.5" fill="#475569">多 session server 共享</text>
         <text x="922" y="379" font-size="10.5" fill="#475569">按组亲和与缓存感知路由</text>
       </g>

       <!-- Router <-> Servers connectors -->
       <line x1="1004" y1="388" x2="1004" y2="410" stroke="#7c3aed" stroke-width="2" marker-end="url(#ss-flow-zh-violet)"/>
       <line x1="1052" y1="414" x2="1052" y2="392" stroke="#7c3aed" stroke-width="2" stroke-dasharray="4 3" marker-end="url(#ss-flow-zh-violet)"/>

       <g>
         <rect x="908" y="414" width="240" height="134" rx="10" fill="#fff7ed" stroke="#ea580c" stroke-width="2"/>
         <text x="922" y="440" font-size="13.5" font-weight="700" fill="#9a3412">SGLang Server</text>
         <rect x="1054" y="424" width="84" height="22" rx="11" fill="#ffedd5" stroke="#fb923c" stroke-width="1"/>
         <text x="1096" y="439" text-anchor="middle" font-size="10.2" font-weight="700" fill="#c2410c">Server 模式</text>
         <text x="922" y="466" font-size="11" fill="#334155">• 多轮 Rollout 推理生成</text>
         <text x="922" y="488" font-size="11" fill="#334155">• 多轮与同组共享前缀 KV Cache</text>
         <text x="922" y="510" font-size="11" fill="#334155">• 权重同步时暂停、更新并恢复</text>
         <text x="922" y="534" font-size="10.5" font-weight="600" fill="#c2410c">与 Actor 训练持续重叠</text>
       </g>

       <!-- ==================== BAND 3: TRAINING & WEIGHT SYNC ==================== -->
       <rect x="118" y="610" width="1048" height="150" rx="12" fill="#eef2ff" stroke="#c7d2fe" stroke-width="1.4"/>
       <rect x="118" y="610" width="7" height="150" rx="3.5" fill="#4f46e5"/>
       <text x="140" y="632" font-size="12.5" font-weight="700" fill="#3730a3">训练与权重同步 · Actor 节点</text>

       <g>
         <rect x="140" y="646" width="684" height="98" rx="10" fill="#ffffff" stroke="#4f46e5" stroke-width="2"/>
         <text x="158" y="668" font-size="13" font-weight="700" fill="#312e81">Actor</text>
         <text x="210" y="668" font-size="11" fill="#64748b">仅对通过过滤与过期检查的有效组计算梯度</text>

         <rect x="158" y="680" width="198" height="50" rx="7" fill="#eef2ff" stroke="#a5b4fc" stroke-width="1.1"/>
         <text x="257" y="701" text-anchor="middle" font-size="11.5" font-weight="700" fill="#3730a3">拉取并装配</text>
         <text x="257" y="719" text-anchor="middle" font-size="10.5" fill="#475569">按引用拉取并拼接多轮</text>

         <line x1="356" y1="705" x2="380" y2="705" stroke="#4f46e5" stroke-width="1.8" marker-end="url(#ss-flow-zh-blue)"/>

         <rect x="384" y="680" width="204" height="50" rx="7" fill="#eef2ff" stroke="#a5b4fc" stroke-width="1.1"/>
         <text x="486" y="701" text-anchor="middle" font-size="11.5" font-weight="700" fill="#3730a3">均衡与算分</text>
         <text x="486" y="719" text-anchor="middle" font-size="10.5" fill="#475569">DP 负载均衡与 Advantage</text>

         <line x1="588" y1="705" x2="612" y2="705" stroke="#4f46e5" stroke-width="1.8" marker-end="url(#ss-flow-zh-blue)"/>

         <rect x="616" y="680" width="192" height="50" rx="7" fill="#eef2ff" stroke="#a5b4fc" stroke-width="1.1"/>
         <text x="712" y="701" text-anchor="middle" font-size="11.5" font-weight="700" fill="#3730a3">参数更新</text>
         <text x="712" y="719" text-anchor="middle" font-size="10.5" fill="#475569">产出新权重版本 v + 1</text>
       </g>

       <g>
         <rect x="908" y="646" width="240" height="98" rx="10" fill="#fff7ed" stroke="#ea580c" stroke-width="2"/>
         <text x="922" y="670" font-size="13" font-weight="700" fill="#9a3412">权重同步</text>
         <text x="922" y="694" font-size="11" fill="#334155">暂停推理服务 → 广播新权重</text>
         <text x="922" y="714" font-size="11" fill="#334155">恢复服务持续生成</text>
         <text x="922" y="734" font-size="10.6" font-weight="600" fill="#c2410c">刷新 Buffer 与 server 版本号</text>
       </g>

       <!-- ==================== ALL INTER-COMPONENT ARROWS ==================== -->

       <!-- 1. Rollout Buffer -> Agent Loop -->
       <line x1="310" y1="240" x2="310" y2="320" stroke="#2563eb" stroke-width="2.4" marker-end="url(#ss-flow-zh-blue)"/>
       <rect x="250" y="253" width="120" height="22" rx="11" fill="#ffffff" stroke="#93c5fd" stroke-width="1.2"/>
       <text x="310" y="268" text-anchor="middle" font-size="11" font-weight="700" fill="#1d4ed8">1. 投放任务组</text>

       <!-- 2. Agent Loop <-> Session Server -->
       <line x1="514" y1="396" x2="584" y2="396" stroke="#7c3aed" stroke-width="2.2" marker-end="url(#ss-flow-zh-violet)"/>
       <text x="551" y="387" text-anchor="middle" font-size="10.3" font-weight="700" fill="#5b21b6">2. 生成请求</text>
       <line x1="588" y1="432" x2="518" y2="432" stroke="#7c3aed" stroke-width="2.2" stroke-dasharray="4 3" marker-end="url(#ss-flow-zh-violet)"/>
       <text x="551" y="449" text-anchor="middle" font-size="10.3" font-weight="600" fill="#6d28d9">模型回复</text>

       <!-- 丢弃 -> 释放（Rollout Buffer 直接删除 Payload Channel 上的 key） -->
       <path d="M 838 240 L 838 504 L 816 504" fill="none" stroke="#64748b" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#ss-flow-zh-slate)"/>
       <rect x="784" y="253" width="108" height="22" rx="11" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.1"/>
       <text x="838" y="268" text-anchor="middle" font-size="10.5" font-weight="600" fill="#475569">丢弃 → 释放</text>

       <!-- 采样与数据面右侧徽章绘制在丢弃虚线之上，避免虚线遮挡徽章边框与文字 -->
       <rect x="794" y="293" width="354" height="22" rx="11" fill="#f3e8ff" stroke="#c4b5fd" stroke-width="1"/>
       <text x="971" y="308" text-anchor="middle" font-size="11" font-weight="600" fill="#5b21b6">rollout 节点 · 持续多轮采样与轨迹本地暂存</text>

       <!-- 3. Session Server <-> SGLang Router -->
       <line x1="824" y1="344" x2="904" y2="344" stroke="#f8fafc" stroke-width="6"/>
       <line x1="824" y1="344" x2="904" y2="344" stroke="#7c3aed" stroke-width="2.2" marker-end="url(#ss-flow-zh-violet)"/>
       <text x="874" y="336" text-anchor="middle" font-size="10.2" font-weight="700" fill="#5b21b6">3. 路由转发</text>
       <line x1="908" y1="370" x2="828" y2="370" stroke="#f8fafc" stroke-width="6"/>
       <line x1="908" y1="370" x2="828" y2="370" stroke="#7c3aed" stroke-width="2.2" stroke-dasharray="4 3" marker-end="url(#ss-flow-zh-violet)"/>
       <text x="874" y="386" text-anchor="middle" font-size="10" font-weight="600" fill="#6d28d9">ids + logp</text>

       <!-- 4. Session Server -> Rollout Buffer -->
       <line x1="652" y1="324" x2="652" y2="244" stroke="#2563eb" stroke-width="2.4" marker-end="url(#ss-flow-zh-blue)"/>
       <rect x="582" y="253" width="140" height="22" rx="11" fill="#ffffff" stroke="#93c5fd" stroke-width="1.2"/>
       <text x="652" y="268" text-anchor="middle" font-size="11" font-weight="700" fill="#1d4ed8">4. 上报轻量元数据</text>

       <!-- 5. Rollout Buffer -> Actor -->
       <path d="M 118 195 L 62 195 L 62 695 L 136 695" fill="none" stroke="#2563eb" stroke-width="2.4" marker-end="url(#ss-flow-zh-blue)"/>
       <rect x="19" y="404" width="86" height="62" rx="10" fill="#ffffff" stroke="#93c5fd" stroke-width="1.3"/>
       <text x="62" y="424" text-anchor="middle" font-size="11" font-weight="700" fill="#1d4ed8">5. 交付</text>
       <text x="62" y="441" text-anchor="middle" font-size="11" font-weight="700" fill="#1d4ed8">有效批次</text>
       <text x="62" y="457" text-anchor="middle" font-size="10.5" fill="#475569">元数据</text>

       <!-- 6. Payload Channels -> Actor -->
       <line x1="666" y1="536" x2="666" y2="642" stroke="#ea580c" stroke-width="2.6" marker-end="url(#ss-flow-zh-orange)"/>
       <rect x="574" y="574" width="184" height="24" rx="12" fill="#fff7ed" stroke="#fdba74" stroke-width="1.2"/>
       <text x="666" y="590" text-anchor="middle" font-size="11" font-weight="700" fill="#c2410c">6. 按引用拉取有效轨迹</text>

       <!-- 7. Actor -> Weight Sync -> SGLang Server -->
       <line x1="824" y1="695" x2="904" y2="695" stroke="#ea580c" stroke-width="2.8" marker-end="url(#ss-flow-zh-orange)"/>
       <line x1="1008" y1="646" x2="1008" y2="552" stroke="#ea580c" stroke-width="3" marker-end="url(#ss-flow-zh-orange)"/>
       <rect x="1018" y="574" width="148" height="24" rx="12" fill="#fff7ed" stroke="#fb923c" stroke-width="1.3"/>
       <text x="1092" y="590" text-anchor="middle" font-size="10.8" font-weight="700" fill="#c2410c">7. 同步权重 v→v+1</text>

       <!-- Side branch: notify Session Server -->
       <path d="M 1008 586 L 794 586 L 794 552" fill="none" stroke="#ea580c" stroke-width="1.6" stroke-dasharray="4 3" marker-end="url(#ss-flow-zh-orange)"/>
       <rect x="838" y="575" width="124" height="21" rx="10.5" fill="#ffffff" stroke="#fdba74" stroke-width="1"/>
       <text x="900" y="589" text-anchor="middle" font-size="10.2" font-weight="600" fill="#c2410c">通知新版本 v+1</text>
     </svg>
   </div>

一次完整的异步训练循环按七个环节运转：

1. **任务投放与准入控制。** Rollout Buffer 从数据集读取 prompt 或初始状态，只要在途组数和缓冲组数都未达上限，就持续向 Agent Loop 投放任务组。
2. **多轮 Agent 交互。** 每个任务组在 rollout 节点上并发执行多条轨迹。每轮由 Agent Loop 通过 session server 发送生成请求，再调用 Tool / Env Worker 执行工具或推进环境，全过程与 Actor 训练重叠。
3. **缓存感知路由与本地持久化。** session server 通过共享的 SGLang Router 将同组请求转发到固定的 SGLang Server 实例以复用前缀 KV Cache；拿到生成结果后先回复 Agent Loop，再在后台把该轮 token、logprob 与权重版本写入本节点的 Payload Channel。
4. **元数据上报与组过滤。** 整组轨迹结束后，session server 只向 Rollout Buffer 上报轻量元数据（奖励、token 数、权重版本与 payload 引用）。Rollout Buffer 丢弃奖励完全相同的组或过期组，并直接在 rollout 侧的 Payload Channel 上删除对应 key，无效数据不会传往主节点。
5. **有效批次交付。** Rollout Buffer 攒够一个训练批次后，把有效组的元数据交给 Actor。
6. **按需拉取与参数更新。** Actor 按引用直接从 rollout 侧的 Payload Channel 拉取有效轨迹，完成 DP 负载均衡、序列装配与参数更新。
7. **权重同步。** 每次优化器更新后，异步 Runner 暂停 SGLang Server 生成，把新权重从 Actor 同步到各推理服务、恢复生成，再刷新 Rollout Buffer 与各 session server 的权重版本号。

单组多轮生命周期
----------------

单个任务组从打开会话到 Actor 拉取或原地释放分为四个阶段：

.. raw:: html

   <div style="margin: 1.25rem 0;">
     <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 630" width="100%" role="img" aria-label="单个多轮任务组从打开会话、多轮交互与异步写入、关闭上报到控制面过滤分流与按需拉取的生命周期" style="display:block;width:100%;max-width:1200px;height:auto;margin:0 auto;font-family:-apple-system,BlinkMacSystemFont,'PingFang SC','Hiragino Sans GB','Microsoft YaHei','Segoe UI',Roboto,Helvetica,Arial,sans-serif;">
       <defs>
         <marker id="ss-seq-zh-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">
           <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#0d9488"/>
         </marker>
         <marker id="ss-seq-zh-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">
           <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#2563eb"/>
         </marker>
         <marker id="ss-seq-zh-orange" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">
           <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#ea580c"/>
         </marker>
         <marker id="ss-seq-zh-violet" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">
           <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#7c3aed"/>
         </marker>
         <marker id="ss-seq-zh-red" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">
           <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#dc2626"/>
         </marker>
       </defs>

       <!-- 白底画布 -->
       <rect x="8" y="8" width="1184" height="614" rx="16" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>

       <!-- Title -->
       <text x="34" y="40" font-size="18.5" font-weight="700" fill="#0f172a">单个多轮任务组的生命周期</text>
       <text x="34" y="62" font-size="12" fill="#64748b">从打开会话、多轮交互复用前缀缓存，到控制面过滤分流与按需拉取训练</text>

       <!-- Highlight band behind Agent Loop lifeline -->
       <rect x="82" y="80" width="194" height="412" rx="12" fill="#f5f3ff" stroke="#ddd6fe" stroke-width="1.2"/>

       <!-- 5 Lifeline Headers -->
       <g>
         <rect x="88" y="88" width="182" height="46" rx="9" fill="#6d28d9" stroke="#5b21b6" stroke-width="1.8"/>
         <text x="179" y="109" text-anchor="middle" font-size="13" font-weight="700" fill="#ffffff">Agent Loop</text>
         <text x="179" y="126" text-anchor="middle" font-size="10.5" fill="#ede9fe">输入 · 生成 · 工具 / 环境</text>
       </g>
       <g>
         <rect x="344" y="88" width="164" height="46" rx="9" fill="#f0fdfa" stroke="#0d9488" stroke-width="1.8"/>
         <text x="426" y="109" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f766e">Session Server</text>
         <text x="426" y="126" text-anchor="middle" font-size="10.5" fill="#0d9488">会话代理与轨迹录制</text>
       </g>
       <g>
         <rect x="582" y="88" width="172" height="46" rx="9" fill="#fff7ed" stroke="#ea580c" stroke-width="1.8"/>
         <text x="668" y="109" text-anchor="middle" font-size="12.5" font-weight="700" fill="#9a3412">Router 与 Server</text>
         <text x="668" y="126" text-anchor="middle" font-size="10.5" fill="#c2410c">按组路由与推理服务</text>
       </g>
       <g>
         <rect x="802" y="88" width="164" height="46" rx="9" fill="#fffbeb" stroke="#d97706" stroke-width="1.8"/>
         <text x="884" y="109" text-anchor="middle" font-size="12.5" font-weight="700" fill="#92400e">Payload Channel</text>
         <text x="884" y="126" text-anchor="middle" font-size="10.5" fill="#b45309">采样节点本地存储</text>
       </g>
       <g>
         <rect x="996" y="88" width="172" height="46" rx="9" fill="#eff6ff" stroke="#2563eb" stroke-width="1.8"/>
         <text x="1082" y="109" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1e3a8a">Buffer &amp; Actor</text>
         <text x="1082" y="126" text-anchor="middle" font-size="10.5" fill="#2563eb">控制面过滤与训练</text>
       </g>

       <!-- Vertical Lifelines (前三条止于阶段 D 之前，避免压字) -->
       <line x1="179" y1="134" x2="179" y2="492" stroke="#a78bfa" stroke-width="2.2" stroke-dasharray="5 4"/>
       <line x1="426" y1="134" x2="426" y2="492" stroke="#5eead4" stroke-width="1.8" stroke-dasharray="5 4"/>
       <line x1="668" y1="134" x2="668" y2="492" stroke="#fdba74" stroke-width="1.8" stroke-dasharray="5 4"/>
       <line x1="884" y1="134" x2="884" y2="594" stroke="#fcd34d" stroke-width="1.8" stroke-dasharray="5 4"/>
       <line x1="1082" y1="134" x2="1082" y2="594" stroke="#93c5fd" stroke-width="1.8" stroke-dasharray="5 4"/>

       <!-- ==================== 阶段 A: 首轮请求 ==================== -->
       <rect x="24" y="150" width="1148" height="104" rx="10" fill="#f8fafc" fill-opacity="0.65" stroke="#e2e8f0" stroke-width="1"/>
       <rect x="24" y="150" width="52" height="104" rx="10" fill="#7c3aed" fill-opacity="0.12"/>
       <text x="50" y="196" text-anchor="middle" font-size="11.5" font-weight="700" fill="#5b21b6">阶段 A</text>
       <text x="50" y="213" text-anchor="middle" font-size="10" font-weight="600" fill="#6d28d9">首轮交互</text>

       <line x1="179" y1="172" x2="420" y2="172" stroke="#7c3aed" stroke-width="2.2" marker-end="url(#ss-seq-zh-violet)"/>
       <text x="302" y="165" text-anchor="middle" font-size="11" font-weight="600" fill="#4c1d95">1. 打开组会话并发送首轮请求</text>

       <line x1="426" y1="188" x2="662" y2="188" stroke="#0d9488" stroke-width="2.2" marker-end="url(#ss-seq-zh-teal)"/>
       <text x="546" y="181" text-anchor="middle" font-size="11" font-weight="600" fill="#0f766e">2. 经 Router 绑定服务并生成</text>

       <line x1="668" y1="214" x2="432" y2="214" stroke="#ea580c" stroke-width="2" marker-end="url(#ss-seq-zh-orange)"/>
       <text x="548" y="207" text-anchor="middle" font-size="10.8" fill="#9a3412">3. 返回 token + logprob + 版本 v</text>

       <line x1="426" y1="226" x2="185" y2="226" stroke="#0d9488" stroke-width="2" marker-end="url(#ss-seq-zh-teal)"/>
       <text x="302" y="242" text-anchor="middle" font-size="10.8" fill="#0f766e">优先回复 Agent Loop</text>

       <line x1="426" y1="238" x2="878" y2="238" stroke="#d97706" stroke-width="2" stroke-dasharray="5 3" marker-end="url(#ss-seq-zh-orange)"/>
       <rect x="608" y="227" width="246" height="20" rx="10" fill="#fffbeb" stroke="#fcd34d" stroke-width="1"/>
       <text x="731" y="241" text-anchor="middle" font-size="10.5" font-weight="600" fill="#92400e">后台异步写入首轮 payload（不阻塞）</text>

       <!-- ==================== 阶段 B: 多轮循环 ==================== -->
       <rect x="24" y="268" width="1148" height="118" rx="10" fill="#f8fafc" fill-opacity="0.65" stroke="#e2e8f0" stroke-width="1"/>
       <rect x="24" y="268" width="52" height="118" rx="10" fill="#0d9488" fill-opacity="0.12"/>
       <text x="50" y="320" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0f766e">阶段 B</text>
       <text x="50" y="337" text-anchor="middle" font-size="10" font-weight="600" fill="#0d9488">多轮循环</text>

       <rect x="92" y="278" width="174" height="28" rx="7" fill="#faf5ff" stroke="#7c3aed" stroke-width="1.4" stroke-dasharray="4 2"/>
       <text x="179" y="296" text-anchor="middle" font-size="11" font-weight="700" fill="#4c1d95">调用工具 / 环境 → 新输入</text>

       <line x1="179" y1="322" x2="420" y2="322" stroke="#7c3aed" stroke-width="2.2" marker-end="url(#ss-seq-zh-violet)"/>
       <text x="302" y="315" text-anchor="middle" font-size="11" font-weight="600" fill="#4c1d95">4. 第 k 轮请求（/generate 或 /v1/chat）</text>

       <line x1="426" y1="336" x2="662" y2="336" stroke="#0d9488" stroke-width="2.4" marker-end="url(#ss-seq-zh-teal)"/>
       <rect x="444" y="312" width="208" height="20" rx="10" fill="#ccfbf1" stroke="#14b8a6" stroke-width="1"/>
       <text x="548" y="326" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f766e">路由至同一绑定服务 · 复用 KV 前缀</text>

       <line x1="668" y1="354" x2="432" y2="354" stroke="#ea580c" stroke-width="2" marker-end="url(#ss-seq-zh-orange)"/>
       <line x1="426" y1="354" x2="185" y2="354" stroke="#0d9488" stroke-width="2" marker-end="url(#ss-seq-zh-teal)"/>
       <text x="302" y="370" text-anchor="middle" font-size="10.8" fill="#0f766e">5. 立即返回下一轮生成结果</text>

       <line x1="426" y1="374" x2="878" y2="374" stroke="#d97706" stroke-width="1.8" stroke-dasharray="5 3" marker-end="url(#ss-seq-zh-orange)"/>
       <rect x="668" y="363" width="166" height="20" rx="10" fill="#fffbeb" stroke="#fcd34d" stroke-width="1"/>
       <text x="751" y="377" text-anchor="middle" font-size="10.5" font-weight="600" fill="#92400e">后台异步追加第 k 轮记录</text>

       <!-- ==================== 阶段 C: 轨迹收尾 ==================== -->
       <rect x="24" y="398" width="1148" height="88" rx="10" fill="#f8fafc" fill-opacity="0.65" stroke="#e2e8f0" stroke-width="1"/>
       <rect x="24" y="398" width="52" height="88" rx="10" fill="#2563eb" fill-opacity="0.1"/>
       <text x="50" y="438" text-anchor="middle" font-size="11.5" font-weight="700" fill="#1d4ed8">阶段 C</text>
       <text x="50" y="455" text-anchor="middle" font-size="10" font-weight="600" fill="#2563eb">轨迹收尾</text>

       <line x1="179" y1="422" x2="420" y2="422" stroke="#7c3aed" stroke-width="2.2" marker-end="url(#ss-seq-zh-violet)"/>
       <text x="302" y="415" text-anchor="middle" font-size="11" font-weight="600" fill="#4c1d95">6. 关闭会话并上报长度与奖励</text>

       <line x1="426" y1="438" x2="878" y2="438" stroke="#d97706" stroke-width="1.8" marker-end="url(#ss-seq-zh-orange)"/>
       <rect x="572" y="427" width="160" height="20" rx="10" fill="#fffbeb" stroke="#fcd34d" stroke-width="1"/>
       <text x="652" y="441" text-anchor="middle" font-size="10.5" font-weight="600" fill="#92400e">封存整组本地 payload</text>

       <line x1="426" y1="466" x2="1076" y2="466" stroke="#2563eb" stroke-width="2.4" marker-end="url(#ss-seq-zh-blue)"/>
       <rect x="614" y="455" width="320" height="22" rx="11" fill="#eff6ff" stroke="#60a5fa" stroke-width="1.2"/>
       <text x="774" y="470" text-anchor="middle" font-size="11" font-weight="700" fill="#1d4ed8">7. 仅上报轻量元数据与 payload 引用（~KB）</text>

       <!-- ==================== 阶段 D: 过滤分流 ==================== -->
       <rect x="24" y="500" width="1148" height="102" rx="10" fill="#f8fafc" fill-opacity="0.65" stroke="#e2e8f0" stroke-width="1"/>
       <rect x="24" y="500" width="52" height="102" rx="10" fill="#ea580c" fill-opacity="0.1"/>
       <text x="50" y="544" text-anchor="middle" font-size="11.5" font-weight="700" fill="#c2410c">阶段 D</text>
       <text x="50" y="561" text-anchor="middle" font-size="10" font-weight="600" fill="#ea580c">过滤分流</text>

       <rect x="92" y="510" width="210" height="34" rx="7" fill="#ecfdf5" stroke="#34d399" stroke-width="1.2"/>
       <text x="197" y="531" text-anchor="middle" font-size="11" font-weight="700" fill="#065f46">✓ 有效组（有奖励差异）</text>

       <line x1="1082" y1="527" x2="890" y2="527" stroke="#ea580c" stroke-width="2.4" marker-end="url(#ss-seq-zh-orange)"/>
       <rect x="916" y="516" width="144" height="22" rx="11" fill="#fff7ed" stroke="#fb923c" stroke-width="1.1"/>
       <text x="988" y="531" text-anchor="middle" font-size="10.5" font-weight="700" fill="#c2410c">8a. 按引用拉取训练</text>

       <text x="326" y="531" font-size="11.2" fill="#334155">Actor 仅拉取参与梯度的有效组，装配多轮序列并更新 policy</text>

       <rect x="92" y="556" width="210" height="34" rx="7" fill="#fef2f2" stroke="#fca5a5" stroke-width="1.2"/>
       <text x="197" y="577" text-anchor="middle" font-size="11" font-weight="700" fill="#991b1b">✗ 无效组（同奖励或过期）</text>

       <line x1="1082" y1="573" x2="890" y2="573" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="5 3" marker-end="url(#ss-seq-zh-red)"/>
       <rect x="916" y="562" width="144" height="22" rx="11" fill="#fef2f2" stroke="#fca5a5" stroke-width="1.1"/>
       <text x="988" y="577" text-anchor="middle" font-size="10.5" font-weight="700" fill="#b91c1c">8b. 原地释放缓存</text>

       <text x="326" y="577" font-size="11.2" fill="#64748b">零跨节点传输，直接在 rollout 节点释放本地内存</text>
     </svg>
   </div>

同一组的所有轨迹固定路由到同一个 session server 和同一个 SGLang Server 实例，让同组样本与多轮交互共享前缀 KV Cache。每轮先返回结果再后台写入，可以把序列化开销隐藏在工具调用或环境步进期间；未通过过滤的组直接按 key 在 rollout 节点原地释放，不占用训练节点带宽。

接入新训练任务
--------------

Runner、Rollout Buffer、session server、Payload Channel、SGLang Server 与 Actor 都是跨任务复用的公共底座。新增多轮训练任务时，无需修改分布式运行时，只需提供任务专属的交互层与配置：

.. list-table::
   :header-rows: 1
   :widths: 24 14 62

   * - 模块
     - 归属
     - 职责
   * - **Agent Loop**
     - 必选
     - 负责 prompt 组织、单条轨迹的多轮交互（token-ID 或 OpenAI chat 接口）、工具或环境调用与最终打分。
   * - **Tool / Env Worker**
     - 可选
     - 在独立进程中封装外部检索或有状态代码沙箱与环境，避免 I/O 阻塞推理。
   * - **数据集与配置**
     - 必选
     - 提供任务 prompt 或初始状态数据集，在 YAML 中开启 ``runner.async_mode: true`` 与 ``session_server.enable: true``，设置 ``agentloop.task_name``，并为 Actor 与 Rollout 分配独立 GPU。

当前内置配置默认支持 Megatron Actor 搭配多轮文本与工具调用 Agent，白盒与黑盒的代码接入边界见 :doc:`新增 Agent <../extending/agents/index>`。如果工作流需要不同的执行调度循环，可按下一节方式在自定义 Runner 中复用同一套数据面。

.. _session-server-custom-runner:

在其他 Runner 中复用数据面
--------------------------

新增普通多轮任务无需改动内置异步 Runner。如需采用其他执行循环（如同步或共置 Runner、自定义多阶段调度，或拥有独立 Runner 的有状态环境工作流），可以将 session server HTTP 代理与本地 Payload Channel 直接接入目标 Runner。

接入 session server 的自定义 Runner 需满足两项契约：

1. **组标识全局唯一。** 每个采样请求都要携带唯一的组 ID 与任务名，供 session server 按组索引会话与本地 payload。
2. **完整批次与原地清理。** 某个组中止或被过滤（如奖励完全相同）时，删除其本地 payload key 并补发新任务，确保 Actor 每步仍收到完整训练批次。

Runner 按四个阶段编排 session server 的生命周期：

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - 阶段
     - 编排职责
   * - **1. 启动进程**
     - 在 rollout 节点上轮询启动 session server Worker 组，在首个 rollout 节点启动共享 SGLang Router，并为每个 session server 创建本地 Payload Channel。
   * - **2. 初始化服务**
     - SGLang Server 就绪后将其地址注册进 Router，启动各 session server 并把服务地址传给 Agent Loop；首次权重同步后下发初始权重版本号，再启动采样。
   * - **3. 每步循环**
     - 将 Payload Channel 传入 Actor 训练，同时监控 session server 服务句柄以便异常退出时及时终止训练；每次权重同步后刷新权重版本号，每步汇总指标。
   * - **4. 清理退出**
     - 先停止全部 session server 并等待在途请求结束，再停止共享 Router。

可参考 Search-R1 入口脚本（\ ``examples/agent/searchr1/train.py``\ ）了解进程启动方式以及内置异步 Runner 的端到端接线。在自定义 Runner 上进入正式训练前，先开启 ``session_server.verify_assembly: true`` 运行数步，确认轨迹逐字段装配与直连路径一致且本地 payload 无堆积。

下一步
------

- **开启与调优训练：** 查阅 :doc:`Agentic 工作流 <../guides/agent-workflows/index>` 中的 :doc:`异步 Agent RL <../guides/async_agentic>` 与 :doc:`Session Server <../guides/session_server>`。
- **编写新任务代码：** 参考 :doc:`新增 Agent <../extending/agents/index>`，实现白盒 Agent Loop 或接入 OpenAI API 黑盒 Agent。
- **查看可运行配方：** 前往 :doc:`Agent 训练 <../examples/agentic/agents/index>` 浏览完整多轮 Agent 配置。
