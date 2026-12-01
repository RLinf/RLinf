Session Server Architecture
===========================

The session server is RLinf's multi-turn trajectory data plane: it fronts SGLang rollout servers over HTTP (``/generate`` and OpenAI-compatible ``/v1/chat/completions``), pins sibling trajectories to the same rollout server for KV prefix reuse, and stores heavy trajectory payloads locally on rollout nodes instead of routing them through the head node.

Conceptually, the session server data plane is independent of execution scheduling and placement: a synchronous or collocated runner can use the same HTTP proxy and local payload channels. The built-in configuration (``session_server.enable: true``) wires the session server into the disaggregated asynchronous runner (``runner.async_mode: true``) with a Megatron actor for multi-turn text and tool-calling agents, which is the end-to-end flow shown below. To connect other actor backends, stateful environments, or a synchronous/custom runner to the same data plane, see :ref:`Reusing the Data Plane in Other Runners <session-server-custom-runner>`.

End-to-End Architecture
-----------------------

In RLinf's built-in asynchronous setup, actor training and rollout generation run on disjoint GPU groups so sampling continues while the actor updates weights. The head and actor nodes handle scheduling and policy updates (control plane and training), while rollout nodes handle inference, multi-turn task interaction, and local payload storage (rollout and data plane).

.. raw:: html

   <div style="margin: 1.25rem 0;">
     <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 790" width="100%" role="img" aria-label="End-to-end session server training architecture showing control plane rollout buffer, rollout and data plane with agent loop, session server, router, SGLang servers, and actor training with weight sync" style="display:block;width:100%;max-width:1200px;height:auto;margin:0 auto;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;">
       <defs>
         <marker id="ss-flow-en-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">
           <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#2563eb"/>
         </marker>
         <marker id="ss-flow-en-violet" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">
           <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#7c3aed"/>
         </marker>
         <marker id="ss-flow-en-orange" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">
           <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#ea580c"/>
         </marker>
         <marker id="ss-flow-en-slate" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto">
           <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#64748b"/>
         </marker>
       </defs>

       <!-- White canvas for light and dark theme readability -->
       <rect x="8" y="8" width="1184" height="774" rx="16" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>

       <!-- Header -->
       <text x="34" y="40" font-size="19" font-weight="700" fill="#0f172a">How Training Works with the Session Server</text>
       <text x="34" y="62" font-size="12" fill="#64748b">Shared control-plane and data-plane flow for multi-turn agents and stateful tool workflows</text>

       <!-- Legend -->
       <g transform="translate(668, 34)">
         <line x1="0" y1="6" x2="24" y2="6" stroke="#2563eb" stroke-width="2.4" marker-end="url(#ss-flow-en-blue)"/>
         <text x="32" y="10" font-size="11.5" fill="#334155">Control / metadata</text>

         <line x1="150" y1="6" x2="174" y2="6" stroke="#7c3aed" stroke-width="2.4" marker-end="url(#ss-flow-en-violet)"/>
         <text x="182" y="10" font-size="11.5" fill="#334155">Agent loop / inference</text>

         <line x1="322" y1="6" x2="346" y2="6" stroke="#ea580c" stroke-width="2.4" marker-end="url(#ss-flow-en-orange)"/>
         <text x="354" y="10" font-size="11.5" fill="#334155">Accepted data / weights</text>
       </g>

       <!-- ==================== TOP BAR: Async Runner ==================== -->
       <rect x="34" y="80" width="1132" height="44" rx="10" fill="#0f172a"/>
       <text x="54" y="107" font-size="13.5" font-weight="700" fill="#ffffff">Async Runner</text>
       <line x1="164" y1="92" x2="164" y2="112" stroke="#334155" stroke-width="1.2"/>
       <text x="180" y="106" font-size="12" fill="#cbd5e1">Head orchestrator · launches worker groups · drives training steps and weight sync</text>
       <rect x="900" y="90" width="248" height="24" rx="12" fill="#1e293b" stroke="#475569" stroke-width="1"/>
       <text x="1024" y="106" text-anchor="middle" font-size="11" font-weight="600" fill="#e2e8f0">Built-in wiring: disaggregated async</text>

       <!-- Runner launch indicators -->
       <line x1="310" y1="124" x2="310" y2="146" stroke="#64748b" stroke-width="1.5" stroke-dasharray="3 3" marker-end="url(#ss-flow-en-slate)"/>
       <line x1="652" y1="124" x2="652" y2="146" stroke="#64748b" stroke-width="1.5" stroke-dasharray="3 3" marker-end="url(#ss-flow-en-slate)"/>
       <line x1="1008" y1="124" x2="1008" y2="146" stroke="#64748b" stroke-width="1.5" stroke-dasharray="3 3" marker-end="url(#ss-flow-en-slate)"/>

       <!-- ==================== BAND 1: CONTROL PLANE (Rollout Buffer) ==================== -->
       <rect x="118" y="150" width="1048" height="90" rx="12" fill="#eff6ff" stroke="#93c5fd" stroke-width="1.4"/>
       <rect x="118" y="150" width="7" height="90" rx="3.5" fill="#2563eb"/>
       <text x="140" y="172" font-size="12.5" font-weight="700" fill="#1d4ed8">Control Plane · Rollout Buffer (Head Node CPU)</text>

       <rect x="722" y="156" width="426" height="22" rx="11" fill="#dbeafe" stroke="#60a5fa" stroke-width="1"/>
       <text x="935" y="171" text-anchor="middle" font-size="11" font-weight="600" fill="#1e40af">Metadata &amp; payload refs only — heavy payloads stay off head node</text>

       <g>
         <rect x="140" y="184" width="214" height="44" rx="8" fill="#ffffff" stroke="#bfdbfe" stroke-width="1.2"/>
         <text x="247" y="202" text-anchor="middle" font-size="12" font-weight="700" fill="#1e3a8a">Task Dataset</text>
         <text x="247" y="219" text-anchor="middle" font-size="10.8" fill="#64748b">Prompts, tasks &amp; initial states</text>
       </g>
       <line x1="354" y1="206" x2="378" y2="206" stroke="#2563eb" stroke-width="1.8" marker-end="url(#ss-flow-en-blue)"/>

       <g>
         <rect x="382" y="184" width="234" height="44" rx="8" fill="#ffffff" stroke="#bfdbfe" stroke-width="1.2"/>
         <text x="499" y="202" text-anchor="middle" font-size="12" font-weight="700" fill="#1e3a8a">Admission Limits</text>
         <text x="499" y="219" text-anchor="middle" font-size="10.8" fill="#64748b">Caps in-flight &amp; buffered groups</text>
       </g>
       <line x1="616" y1="206" x2="640" y2="206" stroke="#2563eb" stroke-width="1.8" marker-end="url(#ss-flow-en-blue)"/>

       <g>
         <rect x="644" y="184" width="234" height="44" rx="8" fill="#ffffff" stroke="#bfdbfe" stroke-width="1.2"/>
         <text x="761" y="202" text-anchor="middle" font-size="12" font-weight="700" fill="#1e3a8a">Group Filter</text>
         <text x="761" y="219" text-anchor="middle" font-size="10.8" fill="#64748b">Drops equal-reward groups early</text>
       </g>
       <line x1="878" y1="206" x2="902" y2="206" stroke="#2563eb" stroke-width="1.8" marker-end="url(#ss-flow-en-blue)"/>

       <g>
         <rect x="906" y="184" width="242" height="44" rx="8" fill="#ffffff" stroke="#bfdbfe" stroke-width="1.2"/>
         <text x="1027" y="202" text-anchor="middle" font-size="12" font-weight="700" fill="#1e3a8a">Staleness &amp; Batching</text>
         <text x="1027" y="219" text-anchor="middle" font-size="10.8" fill="#64748b">Bounds policy lag, emits batches</text>
       </g>

       <!-- ==================== BAND 2: ROLLOUT & DATA PLANE ==================== -->
       <rect x="118" y="286" width="1048" height="276" rx="12" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.4"/>
       <rect x="118" y="286" width="7" height="276" rx="3.5" fill="#7c3aed"/>
       <text x="140" y="308" font-size="12.5" font-weight="700" fill="#5b21b6">Rollout &amp; Data Plane</text>

       <!-- LEFT HERO: Agent Loop (Task-Specific) -->
       <g>
         <rect x="143" y="328" width="374" height="224" rx="12" fill="#6d28d9" fill-opacity="0.08"/>
         <rect x="140" y="324" width="374" height="224" rx="12" fill="#ffffff" stroke="#7c3aed" stroke-width="2.5"/>
         <path d="M 140 336 Q 140 324 152 324 L 502 324 Q 514 324 514 336 L 514 364 L 140 364 Z" fill="#6d28d9"/>
         <text x="156" y="349" font-size="13.5" font-weight="700" fill="#ffffff">Agent Loop</text>
         <rect x="358" y="333" width="144" height="22" rx="11" fill="#4c1d95"/>
         <text x="430" y="348" text-anchor="middle" font-size="10.5" font-weight="700" fill="#ede9fe">Task-Specific Code</text>

         <!-- 3-step cycle -->
         <rect x="154" y="376" width="102" height="60" rx="8" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.2"/>
         <text x="205" y="399" text-anchor="middle" font-size="11.5" font-weight="700" fill="#4c1d95">Prompt / Input</text>
         <text x="205" y="419" text-anchor="middle" font-size="10.3" fill="#475569">Task state</text>

         <line x1="256" y1="406" x2="272" y2="406" stroke="#7c3aed" stroke-width="1.8" marker-end="url(#ss-flow-en-violet)"/>

         <rect x="276" y="376" width="102" height="60" rx="8" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.2"/>
         <text x="327" y="399" text-anchor="middle" font-size="11.5" font-weight="700" fill="#4c1d95">Generate</text>
         <text x="327" y="419" text-anchor="middle" font-size="10.3" fill="#475569">Token-ID / chat</text>

         <line x1="378" y1="406" x2="394" y2="406" stroke="#7c3aed" stroke-width="1.8" marker-end="url(#ss-flow-en-violet)"/>

         <rect x="398" y="376" width="102" height="60" rx="8" fill="#f5f3ff" stroke="#c4b5fd" stroke-width="1.2"/>
         <text x="449" y="399" text-anchor="middle" font-size="11.5" font-weight="700" fill="#4c1d95">Act &amp; Score</text>
         <text x="449" y="419" text-anchor="middle" font-size="10.3" fill="#475569">Tool &amp; reward</text>

         <!-- Loop arrows between 3-step cycle and Tool / Env Worker -->
         <line x1="449" y1="436" x2="449" y2="466" stroke="#7c3aed" stroke-width="2" marker-end="url(#ss-flow-en-violet)"/>
         <text x="438" y="455" text-anchor="end" font-size="10.2" font-weight="600" fill="#6d28d9">tool / env call</text>

         <line x1="205" y1="468" x2="205" y2="440" stroke="#7c3aed" stroke-width="2" stroke-dasharray="4 3" marker-end="url(#ss-flow-en-violet)"/>
         <text x="216" y="455" text-anchor="start" font-size="10.2" font-weight="600" fill="#6d28d9">tool result / obs</text>

         <!-- Docked Tool / Env Worker -->
         <rect x="154" y="470" width="346" height="64" rx="8" fill="#faf5ff" stroke="#7c3aed" stroke-width="1.6" stroke-dasharray="5 3"/>
         <text x="168" y="492" font-size="12" font-weight="700" fill="#4c1d95">Tool / Env Worker (Optional · Task-Specific)</text>
         <text x="168" y="510" font-size="10.6" fill="#334155">External search, code sandboxes, or stateful environments</text>
         <text x="168" y="526" font-size="10.2" fill="#6d28d9">Isolated worker processes keep tool I/O off inference</text>
       </g>

       <!-- CENTER BRIDGE: Session Server -->
       <g>
         <rect x="588" y="324" width="236" height="224" rx="10" fill="#ffffff" stroke="#0d9488" stroke-width="1.8"/>
         <path d="M 588 334 Q 588 324 598 324 L 814 324 Q 824 324 824 334 L 824 360 L 588 360 Z" fill="#f0fdfa"/>
         <line x1="588" y1="360" x2="824" y2="360" stroke="#99f6e4" stroke-width="1.2"/>
         <text x="602" y="347" font-size="13" font-weight="700" fill="#0f766e">Session Server</text>
         <text x="812" y="346" text-anchor="end" font-size="10.5" font-weight="600" fill="#0d9488">HTTP &amp; trace</text>

         <text x="602" y="382" font-size="10.6" fill="#334155">• Exposes /generate &amp; /v1/chat</text>
         <text x="602" y="404" font-size="10.6" fill="#334155">• Records tokens, logprobs, version v</text>
         <text x="602" y="426" font-size="10.6" fill="#334155">• Replies first, writes async</text>
         <text x="602" y="448" font-size="10.6" fill="#334155">• Commits metadata to buffer</text>

         <rect x="600" y="464" width="212" height="72" rx="8" fill="#fffbeb" stroke="#f59e0b" stroke-width="1.5"/>
         <text x="612" y="486" font-size="11.8" font-weight="700" fill="#92400e">Payload Channels (Local)</text>
         <text x="612" y="506" font-size="10.5" fill="#78350f">Turn payloads stay on rollout node</text>
         <text x="612" y="524" font-size="10.5" fill="#78350f">Discarded keys freed locally</text>
       </g>

       <!-- RIGHT COMPUTE: SGLang Router + SGLang Servers -->
       <g>
         <rect x="908" y="324" width="240" height="64" rx="9" fill="#ffffff" stroke="#64748b" stroke-width="1.5"/>
         <text x="922" y="346" font-size="12.5" font-weight="700" fill="#334155">SGLang Router</text>
         <text x="922" y="363" font-size="10.5" fill="#475569">Shared across session servers</text>
         <text x="922" y="379" font-size="10.5" fill="#475569">Group-pinned &amp; cache-aware routing</text>
       </g>

       <!-- Router <-> Servers connectors -->
       <line x1="1004" y1="388" x2="1004" y2="410" stroke="#7c3aed" stroke-width="2" marker-end="url(#ss-flow-en-violet)"/>
       <line x1="1052" y1="414" x2="1052" y2="392" stroke="#7c3aed" stroke-width="2" stroke-dasharray="4 3" marker-end="url(#ss-flow-en-violet)"/>

       <g>
         <rect x="908" y="414" width="240" height="134" rx="10" fill="#fff7ed" stroke="#ea580c" stroke-width="2"/>
         <text x="922" y="440" font-size="13.5" font-weight="700" fill="#9a3412">SGLang Servers</text>
         <rect x="1054" y="424" width="84" height="22" rx="11" fill="#ffedd5" stroke="#fb923c" stroke-width="1"/>
         <text x="1096" y="439" text-anchor="middle" font-size="10.2" font-weight="700" fill="#c2410c">Server Mode</text>
         <text x="922" y="466" font-size="11" fill="#334155">• Multi-turn rollout generation</text>
         <text x="922" y="488" font-size="11" fill="#334155">• Reuses KV prefix cache</text>
         <text x="922" y="510" font-size="11" fill="#334155">• Pause / sync / resume</text>
         <text x="922" y="534" font-size="10.5" font-weight="600" fill="#c2410c">Overlaps continuously with Actor</text>
       </g>

       <!-- ==================== BAND 3: TRAINING & WEIGHT SYNC ==================== -->
       <rect x="118" y="610" width="1048" height="150" rx="12" fill="#eef2ff" stroke="#c7d2fe" stroke-width="1.4"/>
       <rect x="118" y="610" width="7" height="150" rx="3.5" fill="#4f46e5"/>
       <text x="140" y="632" font-size="12.5" font-weight="700" fill="#3730a3">Training &amp; Weight Sync · Actor Nodes</text>

       <g>
         <rect x="140" y="646" width="684" height="98" rx="10" fill="#ffffff" stroke="#4f46e5" stroke-width="2"/>
         <text x="158" y="668" font-size="13" font-weight="700" fill="#312e81">Actor</text>
         <text x="210" y="668" font-size="11" fill="#64748b">Trains only on groups passing filter &amp; staleness checks</text>

         <rect x="158" y="680" width="198" height="50" rx="7" fill="#eef2ff" stroke="#a5b4fc" stroke-width="1.1"/>
         <text x="257" y="701" text-anchor="middle" font-size="11.5" font-weight="700" fill="#3730a3">Fetch &amp; Assemble</text>
         <text x="257" y="719" text-anchor="middle" font-size="10.5" fill="#475569">Pull payloads &amp; pack turns</text>

         <line x1="356" y1="705" x2="380" y2="705" stroke="#4f46e5" stroke-width="1.8" marker-end="url(#ss-flow-en-blue)"/>

         <rect x="384" y="680" width="204" height="50" rx="7" fill="#eef2ff" stroke="#a5b4fc" stroke-width="1.1"/>
         <text x="486" y="701" text-anchor="middle" font-size="11.5" font-weight="700" fill="#3730a3">Balance &amp; Score</text>
         <text x="486" y="719" text-anchor="middle" font-size="10.5" fill="#475569">DP balance &amp; advantages</text>

         <line x1="588" y1="705" x2="612" y2="705" stroke="#4f46e5" stroke-width="1.8" marker-end="url(#ss-flow-en-blue)"/>

         <rect x="616" y="680" width="192" height="50" rx="7" fill="#eef2ff" stroke="#a5b4fc" stroke-width="1.1"/>
         <text x="712" y="701" text-anchor="middle" font-size="11.5" font-weight="700" fill="#3730a3">Policy Update</text>
         <text x="712" y="719" text-anchor="middle" font-size="10.5" fill="#475569">Emits new weights v + 1</text>
       </g>

       <g>
         <rect x="908" y="646" width="240" height="98" rx="10" fill="#fff7ed" stroke="#ea580c" stroke-width="2"/>
         <text x="922" y="670" font-size="13" font-weight="700" fill="#9a3412">Weight Sync</text>
         <text x="922" y="694" font-size="11" fill="#334155">Pause servers → sync weights</text>
         <text x="922" y="714" font-size="11" fill="#334155">Resume continuous generation</text>
         <text x="922" y="734" font-size="10.6" font-weight="600" fill="#c2410c">Update version v + 1 on servers</text>
       </g>

       <!-- ==================== ALL INTER-COMPONENT ARROWS ==================== -->

       <!-- 1. Rollout Buffer -> Agent Loop -->
       <line x1="310" y1="240" x2="310" y2="320" stroke="#2563eb" stroke-width="2.4" marker-end="url(#ss-flow-en-blue)"/>
       <rect x="242" y="253" width="136" height="22" rx="11" fill="#ffffff" stroke="#93c5fd" stroke-width="1.2"/>
       <text x="310" y="268" text-anchor="middle" font-size="11" font-weight="700" fill="#1d4ed8">1. Dispatch groups</text>

       <!-- 2. Agent Loop <-> Session Server -->
       <line x1="514" y1="396" x2="584" y2="396" stroke="#7c3aed" stroke-width="2.2" marker-end="url(#ss-flow-en-violet)"/>
       <text x="551" y="387" text-anchor="middle" font-size="10.3" font-weight="700" fill="#5b21b6">2. Generate</text>
       <line x1="588" y1="432" x2="518" y2="432" stroke="#7c3aed" stroke-width="2.2" stroke-dasharray="4 3" marker-end="url(#ss-flow-en-violet)"/>
       <text x="551" y="449" text-anchor="middle" font-size="10.3" font-weight="600" fill="#6d28d9">Reply</text>

       <!-- Discard -> free (Rollout Buffer directly to Payload Channels via clean x=838 gutter) -->
       <path d="M 838 240 L 838 504 L 816 504" fill="none" stroke="#64748b" stroke-width="1.8" stroke-dasharray="4 3" marker-end="url(#ss-flow-en-slate)"/>
       <rect x="784" y="253" width="108" height="22" rx="11" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.1"/>
       <text x="838" y="268" text-anchor="middle" font-size="10.5" font-weight="600" fill="#475569">Discard → free</text>

       <!-- Band 2 right badge painted above the Discard -> free dashed path so the line tucks cleanly behind it -->
       <rect x="760" y="293" width="388" height="22" rx="11" fill="#f3e8ff" stroke="#c4b5fd" stroke-width="1"/>
       <text x="954" y="308" text-anchor="middle" font-size="11" font-weight="600" fill="#5b21b6">Rollout nodes · continuous multi-turn sampling &amp; local storage</text>

       <!-- 3. Session Server <-> SGLang Router (clean bridges over x=838) -->
       <line x1="824" y1="344" x2="904" y2="344" stroke="#f8fafc" stroke-width="6"/>
       <line x1="824" y1="344" x2="904" y2="344" stroke="#7c3aed" stroke-width="2.2" marker-end="url(#ss-flow-en-violet)"/>
       <text x="874" y="336" text-anchor="middle" font-size="10.2" font-weight="700" fill="#5b21b6">3. Route</text>
       <line x1="908" y1="370" x2="828" y2="370" stroke="#f8fafc" stroke-width="6"/>
       <line x1="908" y1="370" x2="828" y2="370" stroke="#7c3aed" stroke-width="2.2" stroke-dasharray="4 3" marker-end="url(#ss-flow-en-violet)"/>
       <text x="874" y="386" text-anchor="middle" font-size="10" font-weight="600" fill="#6d28d9">ids + logp</text>

       <!-- 4. Session Server -> Rollout Buffer -->
       <line x1="652" y1="324" x2="652" y2="244" stroke="#2563eb" stroke-width="2.4" marker-end="url(#ss-flow-en-blue)"/>
       <rect x="580" y="253" width="144" height="22" rx="11" fill="#ffffff" stroke="#93c5fd" stroke-width="1.2"/>
       <text x="652" y="268" text-anchor="middle" font-size="11" font-weight="700" fill="#1d4ed8">4. Commit metadata</text>

       <!-- 5. Rollout Buffer -> Actor -->
       <path d="M 118 195 L 62 195 L 62 695 L 136 695" fill="none" stroke="#2563eb" stroke-width="2.4" marker-end="url(#ss-flow-en-blue)"/>
       <rect x="19" y="404" width="86" height="62" rx="10" fill="#ffffff" stroke="#93c5fd" stroke-width="1.3"/>
       <text x="62" y="424" text-anchor="middle" font-size="11" font-weight="700" fill="#1d4ed8">5. Deliver</text>
       <text x="62" y="441" text-anchor="middle" font-size="11" font-weight="700" fill="#1d4ed8">accepted</text>
       <text x="62" y="457" text-anchor="middle" font-size="10.5" fill="#475569">batch</text>

       <!-- 6. Payload Channels -> Actor -->
       <line x1="666" y1="536" x2="666" y2="642" stroke="#ea580c" stroke-width="2.6" marker-end="url(#ss-flow-en-orange)"/>
       <rect x="572" y="574" width="188" height="24" rx="12" fill="#fff7ed" stroke="#fdba74" stroke-width="1.2"/>
       <text x="666" y="590" text-anchor="middle" font-size="11" font-weight="700" fill="#c2410c">6. Pull accepted payloads</text>

       <!-- 7. Actor -> Weight Sync -> SGLang Servers -->
       <line x1="824" y1="695" x2="904" y2="695" stroke="#ea580c" stroke-width="2.8" marker-end="url(#ss-flow-en-orange)"/>
       <line x1="1008" y1="646" x2="1008" y2="552" stroke="#ea580c" stroke-width="3" marker-end="url(#ss-flow-en-orange)"/>
       <rect x="1018" y="574" width="148" height="24" rx="12" fill="#fff7ed" stroke="#fb923c" stroke-width="1.3"/>
       <text x="1092" y="590" text-anchor="middle" font-size="10.8" font-weight="700" fill="#c2410c">7. Sync weights v→v+1</text>

       <!-- Side branch: notify Session Server -->
       <path d="M 1008 586 L 794 586 L 794 552" fill="none" stroke="#ea580c" stroke-width="1.6" stroke-dasharray="4 3" marker-end="url(#ss-flow-en-orange)"/>
       <rect x="832" y="575" width="136" height="21" rx="10.5" fill="#ffffff" stroke="#fdba74" stroke-width="1"/>
       <text x="900" y="589" text-anchor="middle" font-size="10.2" font-weight="600" fill="#c2410c">Notify version v+1</text>
     </svg>
   </div>

One training cycle moves through seven steps:

1. **Task dispatch and admission control.** The rollout buffer reads prompts or initial states from the dataset and dispatches task groups while in-flight and buffered group counts stay below their limits.
2. **Multi-turn agent interaction.** Each group runs parallel episode tasks inside the agent loop on rollout nodes. On each turn, the agent loop sends a generation request through the session server, then executes any tool call or environment step in the tool worker while training runs concurrently.
3. **Cache-aware routing and inference.** The session server forwards each turn through the shared SGLang router to the group's pinned rollout server so sibling trajectories and successive turns reuse the KV prefix cache, then replies to the agent loop first while writing the turn's tokens, logprobs, and weight version asynchronously to local payload channels.
4. **Metadata commit and group filtering.** When every trajectory in a group finishes, the session server sends lightweight metadata (rewards, token counts, weight versions, and a payload reference) to the rollout buffer. The buffer drops equal-reward or overly stale groups and deletes their local payloads directly on the rollout-side payload channel.
5. **Accepted batch delivery.** Once enough accepted groups accumulate, the buffer hands their metadata batch to the actor.
6. **On-demand payload fetch and policy update.** The actor pulls accepted payloads directly from the rollout-side payload channels, balances load across data-parallel ranks, assembles training sequences, and updates the policy.
7. **Weight synchronization.** After each optimizer step, the runner pauses generation on the rollout servers, syncs the new weights from the actor, resumes generation, and updates the loaded weight versions on the rollout buffer and every session server.

Multi-Turn Group Lifecycle
--------------------------

Each task group runs through four phases from session open to actor fetch or local drop:

.. raw:: html

   <div style="margin: 1.25rem 0;">
     <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 630" width="100%" role="img" aria-label="Sequence of one multi-turn group through session open, repeated tool-calling turns with async payload writes, session close and metadata commit, and actor fetch or local drop" style="display:block;width:100%;max-width:1200px;height:auto;margin:0 auto;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,Helvetica,Arial,sans-serif;">
       <defs>
         <marker id="ss-seq-en-teal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">
           <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#0d9488"/>
         </marker>
         <marker id="ss-seq-en-blue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">
           <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#2563eb"/>
         </marker>
         <marker id="ss-seq-en-orange" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">
           <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#ea580c"/>
         </marker>
         <marker id="ss-seq-en-violet" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">
           <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#7c3aed"/>
         </marker>
         <marker id="ss-seq-en-red" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="7" markerHeight="7" orient="auto">
           <path d="M 0 1.2 L 9.5 5 L 0 8.8 z" fill="#dc2626"/>
         </marker>
       </defs>

       <!-- White canvas -->
       <rect x="8" y="8" width="1184" height="614" rx="16" fill="#ffffff" stroke="#e2e8f0" stroke-width="1.5"/>

       <!-- Title -->
       <text x="34" y="40" font-size="18.5" font-weight="700" fill="#0f172a">Lifecycle of One Multi-Turn Group</text>
       <text x="34" y="62" font-size="12" fill="#64748b">From session open and tool-calling turns with KV prefix reuse to group filtering and on-demand training</text>

       <!-- Highlight band behind Agent Loop lifeline -->
       <rect x="82" y="80" width="194" height="412" rx="12" fill="#f5f3ff" stroke="#ddd6fe" stroke-width="1.2"/>

       <!-- 5 Lifeline Headers -->
       <g>
         <rect x="88" y="88" width="182" height="46" rx="9" fill="#6d28d9" stroke="#5b21b6" stroke-width="1.8"/>
         <text x="179" y="109" text-anchor="middle" font-size="13" font-weight="700" fill="#ffffff">Agent Loop</text>
         <text x="179" y="126" text-anchor="middle" font-size="10.5" fill="#ede9fe">Prompt · Generate · Tool/Env</text>
       </g>
       <g>
         <rect x="344" y="88" width="164" height="46" rx="9" fill="#f0fdfa" stroke="#0d9488" stroke-width="1.8"/>
         <text x="426" y="109" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f766e">Session Server</text>
         <text x="426" y="126" text-anchor="middle" font-size="10.5" fill="#0d9488">HTTP proxy &amp; recorder</text>
       </g>
       <g>
         <rect x="582" y="88" width="172" height="46" rx="9" fill="#fff7ed" stroke="#ea580c" stroke-width="1.8"/>
         <text x="668" y="109" text-anchor="middle" font-size="12.5" font-weight="700" fill="#9a3412">Router &amp; Server</text>
         <text x="668" y="126" text-anchor="middle" font-size="10.5" fill="#c2410c">Group-pinned inference</text>
       </g>
       <g>
         <rect x="802" y="88" width="164" height="46" rx="9" fill="#fffbeb" stroke="#d97706" stroke-width="1.8"/>
         <text x="884" y="109" text-anchor="middle" font-size="12.5" font-weight="700" fill="#92400e">Payload Channels</text>
         <text x="884" y="126" text-anchor="middle" font-size="10.5" fill="#b45309">Local trace storage</text>
       </g>
       <g>
         <rect x="996" y="88" width="172" height="46" rx="9" fill="#eff6ff" stroke="#2563eb" stroke-width="1.8"/>
         <text x="1082" y="109" text-anchor="middle" font-size="12.5" font-weight="700" fill="#1e3a8a">Buffer &amp; Actor</text>
         <text x="1082" y="126" text-anchor="middle" font-size="10.5" fill="#2563eb">Filter, schedule &amp; train</text>
       </g>

       <!-- Vertical Lifelines (first three end cleanly above Phase D) -->
       <line x1="179" y1="134" x2="179" y2="492" stroke="#a78bfa" stroke-width="2.2" stroke-dasharray="5 4"/>
       <line x1="426" y1="134" x2="426" y2="492" stroke="#5eead4" stroke-width="1.8" stroke-dasharray="5 4"/>
       <line x1="668" y1="134" x2="668" y2="492" stroke="#fdba74" stroke-width="1.8" stroke-dasharray="5 4"/>
       <line x1="884" y1="134" x2="884" y2="594" stroke="#fcd34d" stroke-width="1.8" stroke-dasharray="5 4"/>
       <line x1="1082" y1="134" x2="1082" y2="594" stroke="#93c5fd" stroke-width="1.8" stroke-dasharray="5 4"/>

       <!-- ==================== PHASE A: Turn 1 ==================== -->
       <rect x="24" y="150" width="1148" height="104" rx="10" fill="#f8fafc" fill-opacity="0.65" stroke="#e2e8f0" stroke-width="1"/>
       <rect x="24" y="150" width="52" height="104" rx="10" fill="#7c3aed" fill-opacity="0.12"/>
       <text x="50" y="196" text-anchor="middle" font-size="11" font-weight="700" fill="#5b21b6">Phase A</text>
       <text x="50" y="213" text-anchor="middle" font-size="9.8" font-weight="600" fill="#6d28d9">Turn 1</text>

       <line x1="179" y1="172" x2="420" y2="172" stroke="#7c3aed" stroke-width="2.2" marker-end="url(#ss-seq-en-violet)"/>
       <text x="302" y="165" text-anchor="middle" font-size="11" font-weight="600" fill="#4c1d95">1. Open group session + Turn 1</text>

       <line x1="426" y1="188" x2="662" y2="188" stroke="#0d9488" stroke-width="2.2" marker-end="url(#ss-seq-en-teal)"/>
       <text x="546" y="181" text-anchor="middle" font-size="11" font-weight="600" fill="#0f766e">2. Pin server via router &amp; generate</text>

       <line x1="668" y1="214" x2="432" y2="214" stroke="#ea580c" stroke-width="2" marker-end="url(#ss-seq-en-orange)"/>
       <text x="548" y="207" text-anchor="middle" font-size="10.8" fill="#9a3412">3. Tokens + logprobs + version v</text>

       <line x1="426" y1="226" x2="185" y2="226" stroke="#0d9488" stroke-width="2" marker-end="url(#ss-seq-en-teal)"/>
       <text x="302" y="242" text-anchor="middle" font-size="10.8" fill="#0f766e">Reply immediately to agent loop</text>

       <line x1="426" y1="238" x2="878" y2="238" stroke="#d97706" stroke-width="2" stroke-dasharray="5 3" marker-end="url(#ss-seq-en-orange)"/>
       <rect x="608" y="227" width="246" height="20" rx="10" fill="#fffbeb" stroke="#fcd34d" stroke-width="1"/>
       <text x="731" y="241" text-anchor="middle" font-size="10.5" font-weight="600" fill="#92400e">Write Turn 1 async (non-blocking)</text>

       <!-- ==================== PHASE B: Multi-Turn Loop ==================== -->
       <rect x="24" y="268" width="1148" height="118" rx="10" fill="#f8fafc" fill-opacity="0.65" stroke="#e2e8f0" stroke-width="1"/>
       <rect x="24" y="268" width="52" height="118" rx="10" fill="#0d9488" fill-opacity="0.12"/>
       <text x="50" y="320" text-anchor="middle" font-size="11" font-weight="700" fill="#0f766e">Phase B</text>
       <text x="50" y="337" text-anchor="middle" font-size="9.6" font-weight="600" fill="#0d9488">Tool Loop</text>

       <rect x="92" y="278" width="174" height="28" rx="7" fill="#faf5ff" stroke="#7c3aed" stroke-width="1.4" stroke-dasharray="4 2"/>
       <text x="179" y="296" text-anchor="middle" font-size="11" font-weight="700" fill="#4c1d95">Tool / Env step → next input</text>

       <line x1="179" y1="322" x2="420" y2="322" stroke="#7c3aed" stroke-width="2.2" marker-end="url(#ss-seq-en-violet)"/>
       <text x="302" y="315" text-anchor="middle" font-size="11" font-weight="600" fill="#4c1d95">4. Turn k (/generate or /v1/chat)</text>

       <line x1="426" y1="336" x2="662" y2="336" stroke="#0d9488" stroke-width="2.4" marker-end="url(#ss-seq-en-teal)"/>
       <rect x="440" y="312" width="216" height="20" rx="10" fill="#ccfbf1" stroke="#14b8a6" stroke-width="1"/>
       <text x="548" y="326" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f766e">Same pinned server · KV reuse</text>

       <line x1="668" y1="354" x2="432" y2="354" stroke="#ea580c" stroke-width="2" marker-end="url(#ss-seq-en-orange)"/>
       <line x1="426" y1="354" x2="185" y2="354" stroke="#0d9488" stroke-width="2" marker-end="url(#ss-seq-en-teal)"/>
       <text x="302" y="370" text-anchor="middle" font-size="10.8" fill="#0f766e">5. Next turn reply returned immediately</text>

       <line x1="426" y1="374" x2="878" y2="374" stroke="#d97706" stroke-width="1.8" stroke-dasharray="5 3" marker-end="url(#ss-seq-en-orange)"/>
       <rect x="668" y="363" width="166" height="20" rx="10" fill="#fffbeb" stroke="#fcd34d" stroke-width="1"/>
       <text x="751" y="377" text-anchor="middle" font-size="10.5" font-weight="600" fill="#92400e">Append Turn k record async</text>

       <!-- ==================== PHASE C: Close & Commit ==================== -->
       <rect x="24" y="398" width="1148" height="88" rx="10" fill="#f8fafc" fill-opacity="0.65" stroke="#e2e8f0" stroke-width="1"/>
       <rect x="24" y="398" width="52" height="88" rx="10" fill="#2563eb" fill-opacity="0.1"/>
       <text x="50" y="438" text-anchor="middle" font-size="11" font-weight="700" fill="#1d4ed8">Phase C</text>
       <text x="50" y="455" text-anchor="middle" font-size="9.8" font-weight="600" fill="#2563eb">Finish</text>

       <line x1="179" y1="422" x2="420" y2="422" stroke="#7c3aed" stroke-width="2.2" marker-end="url(#ss-seq-en-violet)"/>
       <text x="302" y="415" text-anchor="middle" font-size="11" font-weight="600" fill="#4c1d95">6. Close session + lengths &amp; reward</text>

       <line x1="426" y1="438" x2="878" y2="438" stroke="#d97706" stroke-width="1.8" marker-end="url(#ss-seq-en-orange)"/>
       <rect x="556" y="427" width="192" height="20" rx="10" fill="#fffbeb" stroke="#fcd34d" stroke-width="1"/>
       <text x="652" y="441" text-anchor="middle" font-size="10.5" font-weight="600" fill="#92400e">Finalize local group payload</text>

       <line x1="426" y1="466" x2="1076" y2="466" stroke="#2563eb" stroke-width="2.4" marker-end="url(#ss-seq-en-blue)"/>
       <rect x="608" y="455" width="332" height="22" rx="11" fill="#eff6ff" stroke="#60a5fa" stroke-width="1.2"/>
       <text x="774" y="470" text-anchor="middle" font-size="11" font-weight="700" fill="#1d4ed8">7. Commit metadata &amp; payload ref (~KB only)</text>

       <!-- ==================== PHASE D: Filter & Dispatch ==================== -->
       <rect x="24" y="500" width="1148" height="102" rx="10" fill="#f8fafc" fill-opacity="0.65" stroke="#e2e8f0" stroke-width="1"/>
       <rect x="24" y="500" width="52" height="102" rx="10" fill="#ea580c" fill-opacity="0.1"/>
       <text x="50" y="544" text-anchor="middle" font-size="11" font-weight="700" fill="#c2410c">Phase D</text>
       <text x="50" y="561" text-anchor="middle" font-size="9.8" font-weight="600" fill="#ea580c">Route</text>

       <rect x="92" y="510" width="210" height="34" rx="7" fill="#ecfdf5" stroke="#34d399" stroke-width="1.2"/>
       <text x="197" y="531" text-anchor="middle" font-size="11" font-weight="700" fill="#065f46">✓ Accepted (variable reward)</text>

       <line x1="1082" y1="527" x2="890" y2="527" stroke="#ea580c" stroke-width="2.4" marker-end="url(#ss-seq-en-orange)"/>
       <rect x="916" y="516" width="144" height="22" rx="11" fill="#fff7ed" stroke="#fb923c" stroke-width="1.1"/>
       <text x="988" y="531" text-anchor="middle" font-size="10.5" font-weight="700" fill="#c2410c">8a. Pull by ref</text>

       <text x="326" y="531" font-size="11.2" fill="#334155">Actor pulls accepted groups, packs turns, and runs policy update</text>

       <rect x="92" y="556" width="210" height="34" rx="7" fill="#fef2f2" stroke="#fca5a5" stroke-width="1.2"/>
       <text x="197" y="577" text-anchor="middle" font-size="11" font-weight="700" fill="#991b1b">✗ Discarded (equal or stale)</text>

       <line x1="1082" y1="573" x2="890" y2="573" stroke="#dc2626" stroke-width="2.2" stroke-dasharray="5 3" marker-end="url(#ss-seq-en-red)"/>
       <rect x="916" y="562" width="144" height="22" rx="11" fill="#fef2f2" stroke="#fca5a5" stroke-width="1.1"/>
       <text x="988" y="577" text-anchor="middle" font-size="10.5" font-weight="700" fill="#b91c1c">8b. Free locally</text>

       <text x="326" y="577" font-size="11.2" fill="#64748b">Zero cross-node transfer: payload channels reclaim rollout-node memory</text>
     </svg>
   </div>

Pinning every trajectory in a group to one session server and one rollout server lets sibling trajectories and successive turns reuse the same KV prefix cache. Replying before writing each turn overlaps payload serialization with tool or environment latency, and deleting dropped keys locally keeps discarded groups off the actor network.

Adapting a New Training Task
----------------------------

The runner, rollout buffer, session server, payload channels, rollout servers, and actor are shared across tasks. Supporting a new multi-turn task leaves that runtime intact; you only supply the task-specific interaction layer and configuration:

.. list-table::
   :header-rows: 1
   :widths: 24 14 62

   * - Layer
     - Scope
     - Responsibility
   * - **Agent Loop**
     - Required
     - Formats task prompts, drives the per-episode multi-turn loop (token-ID or OpenAI chat completions), invokes tools or environments, and returns the trajectory reward.
   * - **Tool / Env Worker**
     - Optional
     - Wraps external tools or stateful sandboxes and environments in isolated worker processes so I/O does not block generation.
   * - **Dataset & Config**
     - Required
     - Provides task prompts or initial states, enables ``runner.async_mode: true`` and ``session_server.enable: true``, sets ``agentloop.task_name``, and assigns disjoint GPU placements for actor and rollout.

The built-in configuration supports a Megatron actor with multi-turn text and tool-calling agents; see :doc:`Add an Agent <../extending/agents/index>` for the white-box and black-box code interfaces. When a workflow needs a different execution schedule, keep the same data plane and wire it into another runner as described next.

.. _session-server-custom-runner:

Reusing the Data Plane in Other Runners
---------------------------------------

Supporting a new task leaves the built-in async runner unchanged. To run a different execution loop—such as a synchronous or collocated runner, a custom multi-stage schedule, or a stateful environment workflow with its own runner—wire the session server HTTP proxy and local payload channels directly into that runner.

Any runner that drives the session server maintains two invariants:

1. **Unique group identity.** Every rollout request carries a unique group ID and task name so session servers can key sessions and local payloads per group.
2. **Complete batches with local cleanup.** When a group is aborted or filtered out (for example, by equal-reward filtering), the runner removes its local payload key and admits a replacement prompt so the actor still receives a full batch.

The runner coordinates the session server across four phases:

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Phase
     - Coordinator Responsibilities
   * - **1. Launch**
     - Launch the session server worker groups round-robin across rollout nodes and one shared SGLang router on the first rollout node, then create local payload channels per session server.
   * - **2. Startup**
     - After rollout servers are ready, register their URLs with the router, start each session server against the router and payload channels, pass the session server URLs to the agent loop, push initial loaded weight versions after the first sync, and start sampling.
   * - **3. Per-step loop**
     - Pass the payload channels to actor training while watching the session server handles so a server crash aborts the run; push updated weight versions after every weight sync and collect session server metrics each step.
   * - **4. Shutdown**
     - Stop every session server and wait for in-flight handlers to finish before stopping the shared router.

For a working end-to-end reference, inspect how the Search-R1 entry script (``examples/agent/searchr1/train.py``) launches the session server worker groups and shared router for the built-in async runner. Before full training on a custom runner, enable ``session_server.verify_assembly: true`` for a few steps to confirm field-by-field parity against the direct path and verify that queued local payloads drain without leaking.

Where to Go Next
----------------

- **Configure and tune runs:** See :doc:`Agentic Workflows <../guides/agent-workflows/index>` for :doc:`Async Agentic RL <../guides/async_agentic>` and :doc:`Session Server <../guides/session_server>`.
- **Implement a new agent task:** Follow :doc:`Add an Agent <../extending/agents/index>` to build a white-box agent loop or connect a black-box OpenAI API agent.
- **Browse end-to-end recipes:** Start from :doc:`Agentic RL <../examples/agentic/agents/index>` for runnable multi-turn agent configurations.
