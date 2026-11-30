新增 Agent
==========

RLinf 支持两种 Agent 接入方式：在框架内编写白盒 Agent，或直接通过 API 接入已有的黑盒 Agent。两条路径都复用 Runner、Rollout Buffer 与 session server，无需修改分布式运行时（架构见 :doc:`Session Server 架构 <../../concepts/session_server_architecture>`）。

.. raw:: html

   <div style="margin: 1.25rem 0;">
     <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 720" width="100%" role="img" aria-label="沿用 RLinf 三层架构展开新 Agent 接入层：左侧高亮白盒与黑盒两种自定义路径，其余控制面、数据面与训练层保持内置折叠" style="display:block;width:100%;max-width:1200px;height:auto;margin:0 auto;font-family:-apple-system,BlinkMacSystemFont,'PingFang SC','Hiragino Sans GB','Microsoft YaHei','Segoe UI',Roboto,Helvetica,Arial,sans-serif;">
       <defs>
         <marker id="ag-idx-zh-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">
           <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#2563eb"/>
         </marker>
         <marker id="ag-idx-zh-violet" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">
           <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#7c3aed"/>
         </marker>
         <marker id="ag-idx-zh-orange" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto">
           <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#ea580c"/>
         </marker>
         <marker id="ag-idx-zh-slate" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
           <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#94a3b8"/>
         </marker>
       </defs>

       <!-- 白底画布 -->
       <rect x="8" y="8" width="1184" height="704" rx="16" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>

       <!-- Header -->
       <text x="34" y="38" font-size="18.5" font-weight="700" fill="#0f172a">新 Agent 代码如何接入 RLinf</text>
       <text x="34" y="59" font-size="12" fill="#64748b">沿用 Session Server 架构的同一套三层拓扑：仅展开需要编写的 Agent 层，其余内置层折叠简述</text>

       <!-- Legend -->
       <g transform="translate(656, 31)">
         <rect x="0" y="0" width="13" height="13" rx="3" fill="#f5f3ff" stroke="#7c3aed" stroke-width="2"/>
         <text x="19" y="10.5" font-size="11" fill="#334155">自定义编写</text>
         <rect x="92" y="0" width="13" height="13" rx="3" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
         <text x="111" y="10.5" font-size="11" fill="#334155">RLinf 内置</text>
         <line x1="184" y1="6.5" x2="206" y2="6.5" stroke="#2563eb" stroke-width="2.2" marker-end="url(#ag-idx-zh-blue)"/>
         <text x="212" y="10.5" font-size="11" fill="#334155">控制 / 元数据</text>
         <line x1="296" y1="6.5" x2="318" y2="6.5" stroke="#7c3aed" stroke-width="2.2" marker-end="url(#ag-idx-zh-violet)"/>
         <text x="324" y="10.5" font-size="11" fill="#334155">HTTP / 工具</text>
         <line x1="402" y1="6.5" x2="424" y2="6.5" stroke="#ea580c" stroke-width="2.4" marker-end="url(#ag-idx-zh-orange)"/>
         <text x="430" y="10.5" font-size="11" fill="#334155">轨迹 / 权重</text>
       </g>

       <!-- ==================== TOP BAR: Runner (内置) ==================== -->
       <rect x="34" y="76" width="1132" height="40" rx="10" fill="#1e293b"/>
       <text x="54" y="101" font-size="13" font-weight="700" fill="#ffffff">Runner</text>
       <line x1="116" y1="87" x2="116" y2="105" stroke="#475569" stroke-width="1.2"/>
       <text x="130" y="100" font-size="11.8" fill="#cbd5e1">内置主控编排 · 启动各 Worker 组 · 驱动训练步与权重版本同步</text>
       <rect x="996" y="85" width="152" height="22" rx="11" fill="#334155" stroke="#64748b" stroke-width="1"/>
       <text x="1072" y="100" text-anchor="middle" font-size="10.8" font-weight="600" fill="#e2e8f0">框架内置 · 无需改动</text>

       <!-- Subtle runner launch indicators -->
       <line x1="360" y1="116" x2="360" y2="136" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="3 3" marker-end="url(#ag-idx-zh-slate)"/>
       <line x1="820" y1="116" x2="820" y2="136" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="3 3" marker-end="url(#ag-idx-zh-slate)"/>
       <line x1="1066" y1="116" x2="1066" y2="136" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="3 3" marker-end="url(#ag-idx-zh-slate)"/>

       <!-- ==================== BAND 1: CONTROL PLANE (内置折叠) ==================== -->
       <rect x="108" y="140" width="1058" height="58" rx="11" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4"/>
       <rect x="108" y="140" width="6" height="58" rx="3" fill="#60a5fa"/>
       <text x="128" y="163" font-size="12.5" font-weight="700" fill="#334155">控制面 · Rollout Buffer（内置）</text>
       <text x="128" y="184" font-size="11" fill="#64748b">数据集 → 准入上限 → 组过滤 → 过期控制与组批 · 仅流转轻量元数据与 payload 引用（详见 Session Server 架构）</text>

       <!-- ==================== BAND 2: ROLLOUT & DATA PLANE ==================== -->
       <rect x="108" y="236" width="1058" height="336" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4"/>
       <rect x="108" y="236" width="7" height="336" rx="3.5" fill="#7c3aed"/>
       <text x="128" y="258" font-size="12.5" font-weight="700" fill="#5b21b6">采样与数据面</text>
       <text x="232" y="258" font-size="11" fill="#64748b">新增 Agent 或任务时，只需编写左侧紫色高亮区块</text>

       <!-- LEFT EXPANDED HERO: YOUR AGENT IMPLEMENTATION -->
       <g>
         <rect x="129" y="274" width="540" height="286" rx="12" fill="#6d28d9" fill-opacity="0.07"/>
         <rect x="126" y="270" width="540" height="286" rx="12" fill="#ffffff" stroke="#7c3aed" stroke-width="2.5"/>
         <path d="M 126 282 Q 126 270 138 270 L 654 270 Q 666 270 666 282 L 666 304 L 126 304 Z" fill="#6d28d9"/>
         <text x="142" y="292" font-size="13.5" font-weight="700" fill="#ffffff">Agent Loop 与工具（任务专属代码）</text>
         <rect x="498" y="276" width="156" height="22" rx="11" fill="#4c1d95"/>
         <text x="576" y="291" text-anchor="middle" font-size="10.5" font-weight="700" fill="#ede9fe">白盒 / 黑盒二选一</text>

         <!-- Path 1: 白盒 -->
         <rect x="140" y="314" width="512" height="114" rx="9" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.3"/>
         <text x="152" y="332" font-size="11.2" font-weight="700" fill="#4c1d95">白盒路径 · 在 RLinf 内编排多轮交互，精确控制 prompt 与 token 掩码</text>

         <rect x="150" y="341" width="270" height="78" rx="7" fill="#ffffff" stroke="#7c3aed" stroke-width="1.4"/>
         <text x="162" y="359" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11.2" font-weight="700" fill="#4c1d95">MultiAgentLoopWorker</text>
         <text x="162" y="377" font-size="10.2" fill="#334155">pre_process_query → 循环 → post_process</text>
         <text x="162" y="394" font-size="10.2" fill="#334155">@register_toolcall_parser 与奖励计算</text>
         <text x="162" y="411" font-size="9.8" fill="#6d28d9">同步固定批使用 AgentLoopWorker</text>

         <line x1="420" y1="371" x2="444" y2="371" stroke="#7c3aed" stroke-width="1.8" marker-end="url(#ag-idx-zh-violet)"/>
         <line x1="448" y1="391" x2="424" y2="391" stroke="#7c3aed" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#ag-idx-zh-violet)"/>

         <rect x="448" y="341" width="194" height="78" rx="7" fill="#faf5ff" stroke="#7c3aed" stroke-width="1.4" stroke-dasharray="5 3"/>
         <text x="460" y="359" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11.5" font-weight="700" fill="#4c1d95">ToolWorker</text>
         <text x="632" y="359" text-anchor="end" font-size="9.8" font-weight="700" fill="#6d28d9">可选</text>
         <text x="460" y="377" font-size="10.2" fill="#334155">无状态工具（检索、计算）</text>
         <text x="460" y="394" font-size="10.2" fill="#334155">有状态（has_session=True）：</text>
         <text x="460" y="411" font-size="10" fill="#475569">代码沙箱、有状态环境</text>

         <!-- Path 2: 黑盒 -->
         <rect x="140" y="438" width="512" height="106" rx="9" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.3"/>
         <text x="152" y="456" font-size="11.2" font-weight="700" fill="#4c1d95">黑盒路径 · 保留外部 Agent 原有编排逻辑，无需重写</text>

         <rect x="150" y="465" width="234" height="70" rx="7" fill="#ffffff" stroke="#7c3aed" stroke-width="1.4"/>
         <text x="162" y="483" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11.2" font-weight="700" fill="#4c1d95">MultiAgentLoopWorker</text>
         <text x="162" y="501" font-size="10.3" fill="#334155">覆写 run_session_trajectory()</text>
         <text x="162" y="518" font-size="10.2" fill="#6d28d9">传入会话 base_url 并返回奖励</text>

         <line x1="384" y1="492" x2="408" y2="492" stroke="#7c3aed" stroke-width="1.8" marker-end="url(#ag-idx-zh-violet)"/>
         <line x1="412" y1="510" x2="388" y2="510" stroke="#7c3aed" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#ag-idx-zh-violet)"/>

         <rect x="412" y="465" width="230" height="70" rx="7" fill="#faf5ff" stroke="#7c3aed" stroke-width="1.4" stroke-dasharray="5 3"/>
         <text x="424" y="483" font-size="11.5" font-weight="700" fill="#4c1d95">已有外部 Agent</text>
         <text x="424" y="501" font-size="10.3" fill="#334155">OpenAI SDK、AutoGen 或自建应用</text>
         <text x="424" y="518" font-size="10.2" fill="#475569">保留原有提示词与工具循环</text>
       </g>

       <!-- CENTER-RIGHT BUILT-IN: Session Server + Payload Channels -->
       <g>
         <rect x="756" y="270" width="184" height="286" rx="10" fill="#ffffff" stroke="#0d9488" stroke-width="1.6"/>
         <path d="M 756 280 Q 756 270 766 270 L 930 270 Q 940 270 940 280 L 940 302 L 756 302 Z" fill="#f0fdfa"/>
         <line x1="756" y1="302" x2="940" y2="302" stroke="#99f6e4" stroke-width="1.1"/>
         <text x="768" y="291" font-size="12.2" font-weight="700" fill="#0f766e">Session Server</text>
         <text x="928" y="291" text-anchor="end" font-size="9.8" font-weight="600" fill="#0d9488">内置</text>

         <text x="768" y="324" font-size="10.5" fill="#334155">• /generate 与</text>
         <text x="776" y="340" font-size="10.5" fill="#334155">/v1/chat/completions</text>
         <text x="768" y="362" font-size="10.5" fill="#334155">• 同组固定路由与录制</text>
         <text x="768" y="384" font-size="10.5" fill="#334155">• 后台本地写入轨迹</text>
         <text x="768" y="406" font-size="10.5" fill="#334155">• 仅上报轻量元数据</text>
         <text x="768" y="430" font-size="10" fill="#94a3b8">（细节略）</text>

         <rect x="766" y="458" width="164" height="86" rx="8" fill="#fffbeb" stroke="#f59e0b" stroke-width="1.4"/>
         <text x="776" y="480" font-size="11.2" font-weight="700" fill="#92400e">Payload Channel</text>
         <text x="776" y="499" font-size="10.2" fill="#78350f">rollout 节点本地暂存</text>
         <text x="776" y="517" font-size="10.2" fill="#78350f">token 与 logprob</text>
         <text x="776" y="534" font-size="10" fill="#92400e">被过滤组原地释放</text>
       </g>

       <!-- FAR-RIGHT BUILT-IN: SGLang Router + SGLang Servers -->
       <g>
         <rect x="984" y="270" width="168" height="92" rx="9" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>
         <text x="996" y="292" font-size="12" font-weight="700" fill="#334155">SGLang Router</text>
         <text x="996" y="311" font-size="10.2" fill="#64748b">共享 HTTP 代理</text>
         <text x="996" y="328" font-size="10.2" fill="#64748b">按组亲和路由</text>
         <text x="996" y="347" font-size="9.8" fill="#94a3b8">内置</text>
       </g>

       <line x1="1050" y1="362" x2="1050" y2="394" stroke="#7c3aed" stroke-width="1.8" marker-end="url(#ag-idx-zh-violet)"/>
       <line x1="1086" y1="398" x2="1086" y2="366" stroke="#7c3aed" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#ag-idx-zh-violet)"/>

       <g>
         <rect x="984" y="398" width="168" height="158" rx="9" fill="#ffffff" stroke="#fdba74" stroke-width="1.6"/>
         <text x="996" y="422" font-size="12.2" font-weight="700" fill="#9a3412">SGLang Server</text>
         <text x="996" y="442" font-size="10.2" fill="#64748b">Server 模式（HTTP）</text>
         <text x="996" y="464" font-size="10.2" fill="#334155">• Rollout 推理生成</text>
         <text x="996" y="484" font-size="10.2" fill="#334155">• 前缀 KV Cache 复用</text>
         <text x="996" y="504" font-size="10.2" fill="#334155">• 暂停 / 同步 / 恢复</text>
         <text x="996" y="538" font-size="9.8" fill="#94a3b8">内置（细节略）</text>
       </g>

       <!-- ==================== BAND 3: TRAINING & WEIGHT SYNC (内置折叠) ==================== -->
       <rect x="108" y="614" width="1058" height="82" rx="11" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4"/>
       <rect x="108" y="614" width="6" height="82" rx="3" fill="#818cf8"/>
       <text x="128" y="635" font-size="12.2" font-weight="700" fill="#334155">训练与权重同步（内置 · 细节见 Session Server 架构）</text>

       <rect x="128" y="645" width="796" height="40" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.4"/>
       <text x="144" y="670" font-size="11.5" font-weight="700" fill="#312e81">Actor</text>
       <text x="192" y="670" font-size="10.8" fill="#64748b">从 Payload Channel 按引用拉取有效轨迹 · DP 均衡 · 更新模型权重</text>

       <line x1="924" y1="665" x2="980" y2="665" stroke="#ea580c" stroke-width="2.4" marker-end="url(#ag-idx-zh-orange)"/>

       <rect x="984" y="645" width="168" height="40" rx="8" fill="#fff7ed" stroke="#fdba74" stroke-width="1.5"/>
       <text x="1068" y="669" text-anchor="middle" font-size="11.5" font-weight="700" fill="#9a3412">权重同步 (v→v+1)</text>

       <!-- ==================== ACCURATE INTER-COMPONENT ARROWS ==================== -->

       <!-- Band 1 -> Agent Loop (投放任务组) -->
       <line x1="360" y1="198" x2="360" y2="266" stroke="#2563eb" stroke-width="2.2" marker-end="url(#ag-idx-zh-blue)"/>
       <rect x="304" y="206" width="112" height="22" rx="11" fill="#ffffff" stroke="#93c5fd" stroke-width="1.2"/>
       <text x="360" y="221" text-anchor="middle" font-size="10.8" font-weight="700" fill="#1d4ed8">投放任务组</text>

       <!-- Agent Loop <-> Session Server (共享 HTTP，不与白盒/黑盒硬绑定) -->
       <line x1="666" y1="392" x2="752" y2="392" stroke="#7c3aed" stroke-width="2.2" marker-end="url(#ag-idx-zh-violet)"/>
       <text x="711" y="382" text-anchor="middle" font-size="10.2" font-weight="700" fill="#5b21b6">HTTP</text>
       <line x1="756" y1="422" x2="670" y2="422" stroke="#7c3aed" stroke-width="2" stroke-dasharray="4 3" marker-end="url(#ag-idx-zh-violet)"/>
       <text x="711" y="438" text-anchor="middle" font-size="9.5" font-weight="600" fill="#6d28d9">/generate 或</text>
       <text x="711" y="451" text-anchor="middle" font-size="9.5" font-weight="600" fill="#6d28d9">/v1/chat</text>

       <!-- Session Server <-> SGLang Router (HTTP) -->
       <line x1="940" y1="306" x2="980" y2="306" stroke="#7c3aed" stroke-width="2" marker-end="url(#ag-idx-zh-violet)"/>
       <text x="962" y="298" text-anchor="middle" font-size="9.5" font-weight="700" fill="#5b21b6">HTTP</text>
       <line x1="984" y1="330" x2="944" y2="330" stroke="#7c3aed" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#ag-idx-zh-violet)"/>

       <!-- Session Server -> Rollout Buffer (上报元数据) -->
       <line x1="820" y1="270" x2="820" y2="202" stroke="#2563eb" stroke-width="2.2" marker-end="url(#ag-idx-zh-blue)"/>
       <rect x="760" y="206" width="120" height="22" rx="11" fill="#ffffff" stroke="#93c5fd" stroke-width="1.2"/>
       <text x="820" y="221" text-anchor="middle" font-size="10.8" font-weight="700" fill="#1d4ed8">上报轻量元数据</text>

       <!-- Rollout Buffer -> Actor (有效批次，左侧通道) -->
       <path d="M 108 169 L 56 169 L 56 665 L 124 665" fill="none" stroke="#2563eb" stroke-width="2.2" marker-end="url(#ag-idx-zh-blue)"/>
       <rect x="18" y="388" width="76" height="54" rx="9" fill="#ffffff" stroke="#93c5fd" stroke-width="1.2"/>
       <text x="56" y="408" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1d4ed8">交付</text>
       <text x="56" y="424" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1d4ed8">有效批次</text>
       <text x="56" y="437" text-anchor="middle" font-size="9.5" fill="#64748b">元数据</text>

       <!-- Payload Channels -> Actor (按引用拉取有效轨迹) -->
       <line x1="848" y1="544" x2="848" y2="641" stroke="#ea580c" stroke-width="2.5" marker-end="url(#ag-idx-zh-orange)"/>
       <rect x="762" y="581" width="172" height="22" rx="11" fill="#fff7ed" stroke="#fdba74" stroke-width="1.2"/>
       <text x="848" y="596" text-anchor="middle" font-size="10.5" font-weight="700" fill="#c2410c">按引用拉取有效轨迹</text>

       <!-- Weight Sync -> SGLang Servers -->
       <line x1="1068" y1="645" x2="1068" y2="560" stroke="#ea580c" stroke-width="2.6" marker-end="url(#ag-idx-zh-orange)"/>
       <rect x="1014" y="581" width="108" height="22" rx="11" fill="#fff7ed" stroke="#fb923c" stroke-width="1.2"/>
       <text x="1068" y="596" text-anchor="middle" font-size="10.5" font-weight="700" fill="#c2410c">同步权重</text>
     </svg>
   </div>

选择接入路径
------------

.. list-table::
   :header-rows: 1
   :widths: 20 56 24

   * - Agent 类型
     - 说明与示例
     - 接入路径
   * - **白盒 Agent**
     - 在 RLinf 内部实现多轮交互与工具调用，直接控制每轮提示词、工具解析、有状态工具（\ ``has_session=True``\ ，如代码沙箱或有状态环境）与 token 掩码。
     - :doc:`白盒 Agent <../new_agent>`
   * - **黑盒 Agent**
     - 独立在外部编排、仅通过 OpenAI 兼容 API（\ ``/v1/chat/completions``\ ）调用模型的 Agent，无需改写原有流程（例如 OpenAI SDK、AutoGen 或自有框架实现的 Agent）。
     - :doc:`黑盒 Agent <../openai_agent>`

.. toctree::
   :hidden:

   白盒 Agent <../new_agent>
   黑盒 Agent <../openai_agent>
