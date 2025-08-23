# mcp-client 使用说明

## 环境准备
- Python 3.11 建议
- 推荐使用 uv（已附带 `uv.lock`）

## 安装依赖
```bash
cd "/Users/xiamu/Desktop/LangChain公开课/mcp-client"
uv sync
```

## 配置 .env
在项目根目录创建 `.env`（同本文件夹），二选一：

- OpenAI：
```
LLM_PROVIDER=openai
LLM_API_KEY=sk-...
MODEL=gpt-4o-mini
# BASE_URL 留空或不填
```

- DeepSeek（OpenAI 协议兼容）：
```
LLM_PROVIDER=deepseek
LLM_API_KEY=sk-...
MODEL=deepseek-chat
BASE_URL=https://api.deepseek.com
```

## 运行
```bash
uv run client.py
```
启动后会打印“LLM 配置摘要”“已连接到下列服务器”“汇总的工具”，并进入交互。

## 常见问题
- 401 Unauthorized / invalid_api_key：
  - API Key 错误或与 `BASE_URL`/供应商不匹配。
  - OpenAI：只需要 `LLM_API_KEY`，`BASE_URL` 留空。
  - DeepSeek：`LLM_API_KEY` + `BASE_URL=https://api.deepseek.com`。
- 未加载到工具：
  - 检查 `servers_config.json` 路径与内容；
  - 确认运行目录在本项目根目录；
  - 服务器脚本可独立以 `python weather_server.py` 启动无异常。

## 自检命令
- 查看环境是否被正确读取：
```bash
uv run python -c 'from client import Configuration; c=Configuration(); c.log_summary()'
```

- 列出已聚合的工具（临时打印）：
在 `client.py` 的 `connect_to_servers` 之后插入：
```python
import json; print(json.dumps(self.all_tools, ensure_ascii=False, indent=2))
```
然后 `uv run client.py` 观察输出。
