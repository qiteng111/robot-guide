# robo-guide

机器人导购系统，包含推理(inference)模块和状态管理(manager)模块。

## 项目结构

- **`client*`**: 包含与用户交互的客户端代码。
  - `client.py`: 一个部署于机器人上可通过命令行交互的客户端。
  - `client_gradio.py`: 一个基于Gradio的Web图形界面客户端（用于调试）。
- **`inference/`**: 负责运行模型的推理服务。
  - `server.py`: 推理服务的入口。
  - `echo/`: 包含模型的具体实现和工具。
- **`manager/`**: 核心业务逻辑和状态管理服务。
  - `server.py`: 管理服务的入口。
  - `memory/`: 记忆模块，负责处理和存储对话历史和知识。
  - `navigation/`: 导航模块，负责导航和模拟。
  - `product/`: 产品信息管理模块。
  - `system_state/`: 系统状态管理模块。
- **`resources/`**: 存放项目所需的静态资源，如配置文件、数据、图片等。
- **`pyproject.toml`**: 定义项目元数据和Python依赖。

## 系统架构

系统架构参见[导航系统架构](https://www.yuque.com/u28587997/lg5u54/bn5ln3hzc0vb3t07)

## 安装和运行

### 1. 安装 uv

`uv` 是一个高性能的Python包安装和管理工具。

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. 安装依赖

此命令会根据`pyproject.toml`文件安装所有必需的依赖项。

```bash
uv sync
```

### 3. 外部依赖

外部服务依赖可在`shared/config.py`中进行配置，默认情况如下：

- ASR服务：部署于3090-1.cofenet.cn:10095
- LLM服务：部署于3090-1.cofenet.cn:10001
- DeepFace服务：部署于推理和管理服务同一服务器:5000

### 3. 运行服务

需要在两个不同的终端中分别启动推理服务和管理服务。最好将推理服务和管理服务放在具有GPU的服务器上，客户端运行于机器人上，并保证服务器和客户端之间可以互相访问（如使用tailscale）。

**A. 启动推理服务 (Inference Server)**

该服务负责加载模型并进行推理。请将命令中的`/path/to/model`替换为实际的模型路径。

```bash
# 在服务器第一个终端中运行
uv run -m inference.server --port 9099 --static none --echov-path /path/to/model
```

**B. 启动管理服务 (Manager Server)**

该服务负责全局状态管理和工具调用。请将命令中的`/path/to/model`和`--navi-agent-url`替换为实际配置。

`/path/to/model`与推理服务保持一致即可。

`--navi-agent-url`为导航Agent的服务，一般位于机器人身上，如果需要通过代理服务器访问（比如在上庄机器上使用tailscale时，可同时指定`--navi-proxy-url`。举例说明：如果导航agent位于本机(uv run manager/navigation/simulator.py)，那么`--navi-agent-url http://127.0.0.1:8080`；如果导航agent位于夸父机器人上位机(kuavo-up)，同时本机tailscale的http proxy服务端口为1055，那么`--navi-agent-url http://kuavo-up:8080 --navi-proxy-url http://127.0.0.1:1055`

```bash
# 在服务器第二个终端中运行
uv run -m manager.server --port 9100 --tokenizer-path /path/to/model --navi-agent-url http://127.0.0.1:8080
```

**C. Navigation Simulator服务（可选）**

开发调试时，可在本地启动导航模拟服务，用于模拟运行在机器人上的导航和手环服务。服务成功启动后将运行于8080端口。

```bash
uv run manager/navigation/simulator.py --port 8080
```

### 4. 运行客户端

在机器人真机部署时，一般使用命令行客户端，如果是本地调试，可以使用Gradio Web客户端。假设服务器主机名为shangzhuang

**A. 命令行客户端**

```bash
# 在机器人终端中运行
uv run client.py --url http://shangzhuang:9099 --vision-url http://shangzhuang:9100
```

**B. Gradio Web客户端**

这将启动一个Web界面，可以通过浏览器`http://localhost:50000`来访问。

```bash
# 在本地终端中运行
uv run client_gradio.py --url http://shangzhuang:9099 --vision-url http://shangzhuang:9100
```
