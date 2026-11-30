Add an Agent
============

RLinf supports two ways to bring an agent into RL training—pick the path based on whether you build the agent inside RLinf or connect an existing one over API. Both paths reuse RLinf's runner, rollout buffer, and session server without changing the distributed runtime (see :doc:`Session Server Architecture <../../concepts/session_server_architecture>`).

.. raw:: html

   <div style="margin: 1.25rem 0;">
     <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 720" width="100%" role="img" aria-label="Three-band RLinf architecture with the custom agent layer expanded into white-box and black-box paths while built-in buffer, session server, SGLang servers, and actor layers stay simplified" style="display:block;width:100%;max-width:1200px;height:auto;margin:0 auto;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;">
       <defs>
         <marker id="ag-idx-en-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">
           <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#2563eb"/>
         </marker>
         <marker id="ag-idx-en-violet" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">
           <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#7c3aed"/>
         </marker>
         <marker id="ag-idx-en-orange" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7.5" markerHeight="7.5" orient="auto">
           <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#ea580c"/>
         </marker>
         <marker id="ag-idx-en-slate" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
           <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#94a3b8"/>
         </marker>
       </defs>

       <!-- White canvas -->
       <rect x="8" y="8" width="1184" height="704" rx="16" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>

       <!-- Header -->
       <text x="34" y="38" font-size="18.5" font-weight="700" fill="#0f172a">Where Your Agent Code Plugs Into RLinf</text>
       <text x="34" y="59" font-size="12" fill="#64748b">Same 3-band architecture as Session Server Architecture: agent layer expanded, built-in runtime layers simplified</text>

       <!-- Legend -->
       <g transform="translate(650, 31)">
         <rect x="0" y="0" width="13" height="13" rx="3" fill="#f5f3ff" stroke="#7c3aed" stroke-width="2"/>
         <text x="19" y="10.5" font-size="11" fill="#334155">You implement</text>
         <rect x="112" y="0" width="13" height="13" rx="3" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.5"/>
         <text x="131" y="10.5" font-size="11" fill="#334155">Built-in</text>
         <line x1="186" y1="6.5" x2="208" y2="6.5" stroke="#2563eb" stroke-width="2.2" marker-end="url(#ag-idx-en-blue)"/>
         <text x="214" y="10.5" font-size="11" fill="#334155">Control</text>
         <line x1="270" y1="6.5" x2="292" y2="6.5" stroke="#7c3aed" stroke-width="2.2" marker-end="url(#ag-idx-en-violet)"/>
         <text x="298" y="10.5" font-size="11" fill="#334155">HTTP / Tool</text>
         <line x1="378" y1="6.5" x2="400" y2="6.5" stroke="#ea580c" stroke-width="2.4" marker-end="url(#ag-idx-en-orange)"/>
         <text x="406" y="10.5" font-size="11" fill="#334155">Payloads / Weights</text>
       </g>

       <!-- ==================== TOP BAR: Runner (Built-in) ==================== -->
       <rect x="34" y="76" width="1132" height="40" rx="10" fill="#1e293b"/>
       <text x="54" y="101" font-size="13" font-weight="700" fill="#ffffff">Runner</text>
       <line x1="116" y1="87" x2="116" y2="105" stroke="#475569" stroke-width="1.2"/>
       <text x="130" y="100" font-size="11.8" fill="#cbd5e1">Built-in orchestrator · launches worker groups · drives training steps and weight sync</text>
       <rect x="984" y="85" width="164" height="22" rx="11" fill="#334155" stroke="#64748b" stroke-width="1"/>
       <text x="1066" y="100" text-anchor="middle" font-size="10.8" font-weight="600" fill="#e2e8f0">Built-in · unchanged</text>

       <!-- Subtle runner launch indicators -->
       <line x1="360" y1="116" x2="360" y2="136" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="3 3" marker-end="url(#ag-idx-en-slate)"/>
       <line x1="820" y1="116" x2="820" y2="136" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="3 3" marker-end="url(#ag-idx-en-slate)"/>
       <line x1="1066" y1="116" x2="1066" y2="136" stroke="#94a3b8" stroke-width="1.4" stroke-dasharray="3 3" marker-end="url(#ag-idx-en-slate)"/>

       <!-- ==================== BAND 1: CONTROL PLANE (Built-in, Compact) ==================== -->
       <rect x="108" y="140" width="1058" height="58" rx="11" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4"/>
       <rect x="108" y="140" width="6" height="58" rx="3" fill="#60a5fa"/>
       <text x="128" y="163" font-size="12.5" font-weight="700" fill="#334155">Control Plane · Rollout Buffer (Built-in)</text>
       <text x="128" y="184" font-size="11" fill="#64748b">Dataset → Admission limits → Group filter → Staleness &amp; batching · metadata &amp; payload refs only (details in Session Server Architecture)</text>

       <!-- ==================== BAND 2: ROLLOUT & DATA PLANE ==================== -->
       <rect x="108" y="236" width="1058" height="336" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4"/>
       <rect x="108" y="236" width="7" height="336" rx="3.5" fill="#7c3aed"/>
       <text x="128" y="258" font-size="12.5" font-weight="700" fill="#5b21b6">Rollout &amp; Data Plane</text>
       <text x="276" y="258" font-size="11" fill="#64748b">Only the highlighted left block changes when adding a new agent or task</text>

       <!-- LEFT EXPANDED HERO: YOUR AGENT IMPLEMENTATION -->
       <g>
         <rect x="129" y="274" width="540" height="286" rx="12" fill="#6d28d9" fill-opacity="0.07"/>
         <rect x="126" y="270" width="540" height="286" rx="12" fill="#ffffff" stroke="#7c3aed" stroke-width="2.5"/>
         <path d="M 126 282 Q 126 270 138 270 L 654 270 Q 666 270 666 282 L 666 304 L 126 304 Z" fill="#6d28d9"/>
         <text x="142" y="292" font-size="13.5" font-weight="700" fill="#ffffff">Agent Loop &amp; Tools (Your Code)</text>
         <rect x="466" y="276" width="188" height="22" rx="11" fill="#4c1d95"/>
         <text x="560" y="291" text-anchor="middle" font-size="10.5" font-weight="700" fill="#ede9fe">Pick White-Box or Black-Box</text>

         <!-- Path 1: White-Box -->
         <rect x="140" y="314" width="512" height="114" rx="9" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.3"/>
         <text x="152" y="332" font-size="11.2" font-weight="700" fill="#4c1d95">White-Box Path · In-framework orchestration &amp; token-level mask control</text>

         <rect x="150" y="341" width="270" height="78" rx="7" fill="#ffffff" stroke="#7c3aed" stroke-width="1.4"/>
         <text x="162" y="359" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11.2" font-weight="700" fill="#4c1d95">MultiAgentLoopWorker</text>
         <text x="162" y="377" font-size="10.2" fill="#334155">pre_process_query → loop → post_process</text>
         <text x="162" y="394" font-size="10.2" fill="#334155">@register_toolcall_parser + reward</text>
         <text x="162" y="411" font-size="9.8" fill="#6d28d9">Sync fixed-batch uses AgentLoopWorker</text>

         <line x1="420" y1="371" x2="444" y2="371" stroke="#7c3aed" stroke-width="1.8" marker-end="url(#ag-idx-en-violet)"/>
         <line x1="448" y1="391" x2="424" y2="391" stroke="#7c3aed" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#ag-idx-en-violet)"/>

         <rect x="448" y="341" width="194" height="78" rx="7" fill="#faf5ff" stroke="#7c3aed" stroke-width="1.4" stroke-dasharray="5 3"/>
         <text x="460" y="359" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11.5" font-weight="700" fill="#4c1d95">ToolWorker</text>
         <text x="632" y="359" text-anchor="end" font-size="9.8" font-weight="700" fill="#6d28d9">Optional</text>
         <text x="460" y="377" font-size="10.2" fill="#334155">Stateless (search, calc) or</text>
         <text x="460" y="394" font-size="10.2" fill="#334155">stateful (has_session=True):</text>
         <text x="460" y="411" font-size="10" fill="#475569">sandboxes, stateful envs</text>

         <!-- Path 2: Black-Box -->
         <rect x="140" y="438" width="512" height="106" rx="9" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.3"/>
         <text x="152" y="456" font-size="11.2" font-weight="700" fill="#4c1d95">Black-Box Path · Keep external agent orchestration unchanged</text>

         <rect x="150" y="465" width="234" height="70" rx="7" fill="#ffffff" stroke="#7c3aed" stroke-width="1.4"/>
         <text x="162" y="483" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11.2" font-weight="700" fill="#4c1d95">MultiAgentLoopWorker</text>
         <text x="162" y="501" font-size="10.3" fill="#334155">Override run_session_trajectory()</text>
         <text x="162" y="518" font-size="10.2" fill="#6d28d9">Pass session base_url &amp; reward</text>

         <line x1="384" y1="492" x2="408" y2="492" stroke="#7c3aed" stroke-width="1.8" marker-end="url(#ag-idx-en-violet)"/>
         <line x1="412" y1="510" x2="388" y2="510" stroke="#7c3aed" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#ag-idx-en-violet)"/>

         <rect x="412" y="465" width="230" height="70" rx="7" fill="#faf5ff" stroke="#7c3aed" stroke-width="1.4" stroke-dasharray="5 3"/>
         <text x="424" y="483" font-size="11.5" font-weight="700" fill="#4c1d95">Your External Agent</text>
         <text x="424" y="501" font-size="10.3" fill="#334155">OpenAI SDK, AutoGen, or app</text>
         <text x="424" y="518" font-size="10.2" fill="#475569">Keeps own prompts &amp; tool loop</text>
       </g>

       <!-- CENTER-RIGHT BUILT-IN: Session Server + Payload Channels -->
       <g>
         <rect x="756" y="270" width="184" height="286" rx="10" fill="#ffffff" stroke="#0d9488" stroke-width="1.6"/>
         <path d="M 756 280 Q 756 270 766 270 L 930 270 Q 940 270 940 280 L 940 302 L 756 302 Z" fill="#f0fdfa"/>
         <line x1="756" y1="302" x2="940" y2="302" stroke="#99f6e4" stroke-width="1.1"/>
         <text x="768" y="291" font-size="12.2" font-weight="700" fill="#0f766e">Session Server</text>
         <text x="928" y="291" text-anchor="end" font-size="9.8" font-weight="600" fill="#0d9488">Built-in</text>

         <text x="768" y="324" font-size="10.5" fill="#334155">• /generate &amp;</text>
         <text x="776" y="340" font-size="10.5" fill="#334155">/v1/chat/completions</text>
         <text x="768" y="362" font-size="10.5" fill="#334155">• Group pinning &amp; trace</text>
         <text x="768" y="384" font-size="10.5" fill="#334155">• Async local writes</text>
         <text x="768" y="406" font-size="10.5" fill="#334155">• Metadata-only commit</text>
         <text x="768" y="430" font-size="10" fill="#94a3b8">(details omitted)</text>

         <rect x="766" y="458" width="164" height="86" rx="8" fill="#fffbeb" stroke="#f59e0b" stroke-width="1.4"/>
         <text x="776" y="480" font-size="11.2" font-weight="700" fill="#92400e">Payload Channels</text>
         <text x="776" y="499" font-size="10.2" fill="#78350f">Local on rollout node</text>
         <text x="776" y="517" font-size="10.2" fill="#78350f">Tokens &amp; logprobs</text>
         <text x="776" y="534" font-size="10" fill="#92400e">Filtered groups freed</text>
       </g>

       <!-- FAR-RIGHT BUILT-IN: SGLang Router + SGLang Servers -->
       <g>
         <rect x="984" y="270" width="168" height="92" rx="9" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>
         <text x="996" y="292" font-size="12" font-weight="700" fill="#334155">SGLang Router</text>
         <text x="996" y="311" font-size="10.2" fill="#64748b">Shared HTTP proxy</text>
         <text x="996" y="328" font-size="10.2" fill="#64748b">Group-pinned routing</text>
         <text x="996" y="347" font-size="9.8" fill="#94a3b8">Built-in</text>
       </g>

       <line x1="1050" y1="362" x2="1050" y2="394" stroke="#7c3aed" stroke-width="1.8" marker-end="url(#ag-idx-en-violet)"/>
       <line x1="1086" y1="398" x2="1086" y2="366" stroke="#7c3aed" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#ag-idx-en-violet)"/>

       <g>
         <rect x="984" y="398" width="168" height="158" rx="9" fill="#ffffff" stroke="#fdba74" stroke-width="1.6"/>
         <text x="996" y="422" font-size="12.2" font-weight="700" fill="#9a3412">SGLang Servers</text>
         <text x="996" y="442" font-size="10.2" fill="#64748b">Server mode (HTTP)</text>
         <text x="996" y="464" font-size="10.2" fill="#334155">• Rollout generation</text>
         <text x="996" y="484" font-size="10.2" fill="#334155">• KV prefix reuse</text>
         <text x="996" y="504" font-size="10.2" fill="#334155">• Pause / sync / resume</text>
         <text x="996" y="538" font-size="9.8" fill="#94a3b8">Built-in (details omitted)</text>
       </g>

       <!-- ==================== BAND 3: TRAINING & WEIGHT SYNC (Built-in, Compact) ==================== -->
       <rect x="108" y="614" width="1058" height="82" rx="11" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4"/>
       <rect x="108" y="614" width="6" height="82" rx="3" fill="#818cf8"/>
       <text x="128" y="635" font-size="12.2" font-weight="700" fill="#334155">Training &amp; Weight Sync (Built-in · details in Session Server Architecture)</text>

       <rect x="128" y="645" width="796" height="40" rx="8" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.4"/>
       <text x="144" y="670" font-size="11.5" font-weight="700" fill="#312e81">Actor</text>
       <text x="192" y="670" font-size="10.8" fill="#64748b">Pulls accepted payloads from Payload Channels · balances DP · updates policy weights</text>

       <line x1="924" y1="665" x2="980" y2="665" stroke="#ea580c" stroke-width="2.4" marker-end="url(#ag-idx-en-orange)"/>

       <rect x="984" y="645" width="168" height="40" rx="8" fill="#fff7ed" stroke="#fdba74" stroke-width="1.5"/>
       <text x="1068" y="669" text-anchor="middle" font-size="11.5" font-weight="700" fill="#9a3412">Weight Sync (v→v+1)</text>

       <!-- ==================== ACCURATE INTER-COMPONENT ARROWS ==================== -->

       <!-- Band 1 -> Agent Loop (Dispatch groups) -->
       <line x1="360" y1="198" x2="360" y2="266" stroke="#2563eb" stroke-width="2.2" marker-end="url(#ag-idx-en-blue)"/>
       <rect x="294" y="206" width="132" height="22" rx="11" fill="#ffffff" stroke="#93c5fd" stroke-width="1.2"/>
       <text x="360" y="221" text-anchor="middle" font-size="10.8" font-weight="700" fill="#1d4ed8">Dispatch groups</text>

       <!-- Agent Loop <-> Session Server (Shared HTTP, not bound to path) -->
       <line x1="666" y1="392" x2="752" y2="392" stroke="#7c3aed" stroke-width="2.2" marker-end="url(#ag-idx-en-violet)"/>
       <text x="711" y="382" text-anchor="middle" font-size="10.2" font-weight="700" fill="#5b21b6">HTTP</text>
       <line x1="756" y1="422" x2="670" y2="422" stroke="#7c3aed" stroke-width="2" stroke-dasharray="4 3" marker-end="url(#ag-idx-en-violet)"/>
       <text x="711" y="438" text-anchor="middle" font-size="9.5" font-weight="600" fill="#6d28d9">/generate or</text>
       <text x="711" y="451" text-anchor="middle" font-size="9.5" font-weight="600" fill="#6d28d9">/v1/chat</text>

       <!-- Session Server <-> SGLang Router (HTTP) -->
       <line x1="940" y1="306" x2="980" y2="306" stroke="#7c3aed" stroke-width="2" marker-end="url(#ag-idx-en-violet)"/>
       <text x="962" y="298" text-anchor="middle" font-size="9.5" font-weight="700" fill="#5b21b6">HTTP</text>
       <line x1="984" y1="330" x2="944" y2="330" stroke="#7c3aed" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#ag-idx-en-violet)"/>

       <!-- Session Server -> Rollout Buffer (Commit metadata) -->
       <line x1="820" y1="270" x2="820" y2="202" stroke="#2563eb" stroke-width="2.2" marker-end="url(#ag-idx-en-blue)"/>
       <rect x="750" y="206" width="140" height="22" rx="11" fill="#ffffff" stroke="#93c5fd" stroke-width="1.2"/>
       <text x="820" y="221" text-anchor="middle" font-size="10.8" font-weight="700" fill="#1d4ed8">Commit metadata</text>

       <!-- Rollout Buffer -> Actor (Accepted batch, left lane) -->
       <path d="M 108 169 L 56 169 L 56 665 L 124 665" fill="none" stroke="#2563eb" stroke-width="2.2" marker-end="url(#ag-idx-en-blue)"/>
       <rect x="18" y="388" width="76" height="54" rx="9" fill="#ffffff" stroke="#93c5fd" stroke-width="1.2"/>
       <text x="56" y="408" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1d4ed8">Accepted</text>
       <text x="56" y="424" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1d4ed8">batch</text>
       <text x="56" y="437" text-anchor="middle" font-size="9.5" fill="#64748b">metadata</text>

       <!-- Payload Channels -> Actor (Pull accepted payloads) -->
       <line x1="848" y1="544" x2="848" y2="641" stroke="#ea580c" stroke-width="2.5" marker-end="url(#ag-idx-en-orange)"/>
       <rect x="758" y="581" width="180" height="22" rx="11" fill="#fff7ed" stroke="#fdba74" stroke-width="1.2"/>
       <text x="848" y="596" text-anchor="middle" font-size="10.5" font-weight="700" fill="#c2410c">Pull accepted payloads</text>

       <!-- Weight Sync -> SGLang Servers -->
       <line x1="1068" y1="645" x2="1068" y2="560" stroke="#ea580c" stroke-width="2.6" marker-end="url(#ag-idx-en-orange)"/>
       <rect x="1010" y="581" width="116" height="22" rx="11" fill="#fff7ed" stroke="#fb923c" stroke-width="1.2"/>
       <text x="1068" y="596" text-anchor="middle" font-size="10.5" font-weight="700" fill="#c2410c">Sync weights</text>
     </svg>
   </div>

Choose an Integration Path
--------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 56 24

   * - Agent Type
     - What It Is & Examples
     - Integration Path
   * - **White-Box Agent**
     - Multi-turn logic and tool execution live inside RLinf, giving direct control over prompts, tool parsing, stateful tools (``has_session=True``, such as code sandboxes or environments), and token masks.
     - :doc:`White-Box Agent <../new_agent>`
   * - **Black-Box Agent**
     - An external agent that talks to the model only through the OpenAI Chat API (``/v1/chat/completions``), keeping its own orchestration unchanged (for example an OpenAI SDK, AutoGen, or existing production agent).
     - :doc:`Black-Box Agent <../openai_agent>`

.. toctree::
   :hidden:

   White-Box Agent <../new_agent>
   Black-Box Agent <../openai_agent>
