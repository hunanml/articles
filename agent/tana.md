AIAgent class
1. thin orchestration wrapper
   AIAgent.initialize()
    - buildMcpServers() // memory, yfinance, bing, workiq, devbox
    - getSubagentDefinition() // researcher, doc-writer, code-reviewer, data-analyst
    - provider.initialize() // registers everything with the SDK
1.1 buildMcpServers()
    - 创建MemoryMcpServer,BingSearchMcpServer, WorkIQMcpServer, DevBoxMcpServer
1.2 getSubagentDefinitions()
    - 根据Claude Code SDK中的AgentDefinition定义了几个不同角色的Agent,给定description, prompt, tools, model四个字段就定义了一个agent
1.3 provider.initialize() registers everything with the SDK

2. AIAgent.run
   build systemPrompt: 一种是从调用的时候传进来的options.systemPrompt;一种options.source来构建，从vscode的workspace中读，以及插入用户最近编辑的文件和最近3个访问的文件，然后调用buildCortanaSystemPrompt；一种是通过ContextBuilder.build()来创建。

   buildCortanaSystemPrompt通过10个section的pipeline生成systemprompt。比如buildIdentity就是return 'You are xxx, an AI work assistant ${sourceHint}. **Now: ** ${dateStr}, ${hourStr}'

   createForkedProvider: 用于在历史会话出创建一个新的session，或者在当前会话的末尾创建一个新的会话来探索一个不同的会话方向。
