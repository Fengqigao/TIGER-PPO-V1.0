# TIGER-PPO v1.0 快速开始

本版保留原有五个研究文件，新增本地 K8s Job Controller、Docker、测试及 GitHub CI。
当前默认使用 **KWOK 虚拟 GPU 集群（56 个工作节点，每节点 8 GPU）**，Kubernetes 调度器实际完成 Pod 绑定。历史 checkpoint 已通过真实推理验证，
GPU 线上策略需要匹配的 GPU 集群与实时测量。

## Web 调度控制台

Docker 和 kind 已启动时，在工程目录执行：

```powershell
.\scripts\start-console.ps1
```

在浏览器打开 [http://127.0.0.1:8765](http://127.0.0.1:8765)，即可查看实时节点、任务状态、槽位、调度事件、日志并提交虚拟 GPU 任务。能源研究页面读取历史成本、等待、能源构成、光伏预测审计和典型电价。当前虚拟 GPU 集群实时调度采用 FIFO，三种训练策略提供历史比较；真实 GPU 调度需匹配硬件及测量源。

## 1. 先检查环境（Windows PowerShell）

本地已安装 Docker Desktop（Linux 容器）、kind、kubectl 与独立 Python 3.12 环境。
官方安装链接见 README。解压后在工程根目录依次运行：

```powershell
docker version
kind version
kubectl version --client
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## 2. 创建本地 K8s、构建镜像、运行

如果希望在 PowerShell 中一次运行全部步骤（工具已安装），可以执行：

```powershell
.\scripts\start-local.ps1
```

若需要逐条排查，则使用以下命令。

```powershell
kind create cluster --name tiger-ppo --config k8s/kind-local.yaml
docker build -t tiger-ppo-workload:local .
kind load docker-image tiger-ppo-workload:local --name tiger-ppo
kubectl --context kind-tiger-ppo apply -f k8s/namespace.yaml
.\.venv\Scripts\python.exe -m tiger_ppo.virtual_k8s
.\.venv\Scripts\python.exe -m tiger_ppo.k8s_demo --capacity 448 --virtual-gpu
```

另开一个 PowerShell 窗口监控：

```powershell
kubectl --context kind-tiger-ppo -n tiger-ppo-demo get jobs -w
kubectl --context kind-tiger-ppo -n tiger-ppo-demo get pods -o wide
```

完成后会出现 finished 事件和 Complete 数量。仅在确认不再需要这个演示集群时，
使用 `kind delete cluster --name tiger-ppo` 清理。

## 3. 算法部分

原始算法程序保持在 `scheduler_modules/`，训练入口 `whole_job_gnn_rl.py` 已加入。六个原始文件字节不变。若要检查研究模块的合成数据接口：

```powershell
.\.venv\Scripts\python.exe -m research.smoke_replay
```

合成数据测试使用未训练模型。历史 checkpoint 的严格加载和真实推理已验证，三种训练策略均完成四个测试任务回放。复用权重的命令与实时 observation 接口见 README。

## 4. 本机验收结果

- Docker Linux Engine 29.10.2，WSL 3.0.5，Kubernetes v1.37.0，三节点全部 Ready。
- 四个 CPU 演示 Job 全部 Complete，失败数 0，峰值预留容量 4/4。
- 可替换策略额外验证两个真实 Job，主动等待两次、调换准入顺序，全部完成。
- 原有及新增单元测试共 10 项全部通过。

```powershell
.\.venv\Scripts\python.exe -m research.verify_k8s_policy
```

该命令使用本地 kind 集群验证策略接口。历史模型训练容量为 448 GPU，线上 GPU 测量需另行提供匹配的集群与遥测。CPU 演示结果用于工程验收。

GitHub 发布方法见 README。建议先创建私有仓库；未包含草稿、原始数据与模型权重。
