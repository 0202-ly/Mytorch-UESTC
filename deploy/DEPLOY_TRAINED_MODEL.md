# 使用训练好的模型部署推理服务

这部分的目标不是再训练模型，而是把已经训练好的 MyTorch DonkeyCar 模型作为 gRPC 服务部署出去，让别人可以发送图片得到 steering 推理结果。

## 需要交付给别人什么

最少需要三类东西：

- 项目代码或已构建好的 Docker 镜像。
- 训练好的模型文件，例如：

  ```text
  results/resnet18_mytorch_jit_retrain/20260627_232957/best_mytorch_jit_state.pkl
  ```

- 推理调用方式，也就是 `deploy/grpc/client.py` 或对外 gRPC 接口说明。

注意：`.pkl` 模型文件通常比较大，仓库 `.gitignore` 默认不会提交它。给别人部署时，需要把模型文件单独发给对方，或者放到 Release、网盘、对象存储、制品仓库中。

## 方式一：本机直接启动推理服务

安装推理依赖：

```powershell
python -m pip install grpcio protobuf pillow numpy
```

启动服务：

```powershell
python -m deploy.grpc.server `
  --host 0.0.0.0 `
  --port 50051 `
  --model-path results\resnet18_mytorch_jit_retrain\20260627_232957\best_mytorch_jit_state.pkl `
  --model-name donkeycar_trained_resnet18 `
  --image-height 120 `
  --image-width 160 `
  --default-throttle 0.2
```

健康检查：

```powershell
python -m deploy.grpc.client --address 127.0.0.1:50051 --health
```

图片推理：

```powershell
python -m deploy.grpc.client --address 127.0.0.1:50051 --image data\your_frame.jpg
```

返回结果中的核心字段是：

```json
{
  "steering": 0.1729,
  "throttle": 0.2,
  "raw_steering": 0.1729,
  "model_name": "donkeycar_trained_resnet18",
  "latency_ms": 60.0
}
```

## 方式二：Docker 部署训练好的模型

构建推理镜像：

```powershell
docker build -f deploy\docker\Dockerfile.grpc_py39 -t mytorch-donkeycar-grpc:latest .
```

启动容器，把 `results` 目录挂载到容器的 `/outputs`：

```powershell
docker run --rm -p 50051:50051 `
  -v "${PWD}\results:/outputs:ro" `
  mytorch-donkeycar-grpc:latest `
  python -m deploy.grpc.server `
  --host 0.0.0.0 `
  --port 50051 `
  --model-path /outputs/resnet18_mytorch_jit_retrain/20260627_232957/best_mytorch_jit_state.pkl `
  --model-name donkeycar_trained_resnet18 `
  --image-height 120 `
  --image-width 160 `
  --default-throttle 0.2
```

宿主机调用：

```powershell
python -m deploy.grpc.client --address 127.0.0.1:50051 --image data\your_frame.jpg
```

也可以用 Compose：

```powershell
$env:DONKEYCAR_MODEL_ROOT=".\results"
$env:DONKEYCAR_MODEL_PATH="/outputs/resnet18_mytorch_jit_retrain/20260627_232957/best_mytorch_jit_state.pkl"
docker compose -f deploy\docker\docker-compose.grpc.yml up --build
```

## 方式三：Kubernetes / Minikube 部署训练好的模型

先构建并加载镜像到 Minikube：

```powershell
docker build -f deploy\docker\Dockerfile.grpc_py39 -t mytorch-donkeycar-grpc:latest .
minikube image load mytorch-donkeycar-grpc:latest
```

把本机 `results` 目录挂载给 Minikube。这个命令需要保持运行，不要关闭该终端：

```powershell
minikube mount "${PWD}\results:/models"
```

另开一个 PowerShell，部署服务：

```powershell
kubectl apply -f deploy\k8s\donkeycar-grpc-trained-model.minikube.yaml
kubectl rollout status deployment/mytorch-donkeycar-grpc-trained
```

转发服务端口：

```powershell
kubectl port-forward svc/mytorch-donkeycar-grpc-trained 50051:50051
```

再另开一个 PowerShell 调用推理：

```powershell
python -m deploy.grpc.client --address 127.0.0.1:50051 --health
python -m deploy.grpc.client --address 127.0.0.1:50051 --image data\your_frame.jpg
```

如果模型文件路径不同，需要修改：

```text
deploy/k8s/donkeycar-grpc-trained-model.minikube.yaml
```

里的：

```text
--model-path /models/resnet18_mytorch_jit_retrain/20260627_232957/best_mytorch_jit_state.pkl
```

## Kuflow / Kubeflow 在这里怎么用

`kuflow/operators.py` 和 `kuflow/kfp_pipeline.py` 不是推理服务入口，而是训练任务调度入口。它们的作用是把训练命令封装成“任务算子”，再生成 Kubernetes Job 或 Kubeflow/Argo Pipeline YAML。

生成 DonkeyCar 训练流水线 YAML：

```powershell
python kuflow\kfp_pipeline.py --task donkeycar --output results\donkeycar_pipeline.yaml
```

这适合做训练任务编排。训练完成后，产出的 `.pkl` 再按上面的 Docker/Kubernetes 推理服务方式部署。

## 和 E-06 / E-07 的关系

- E-06 验证 Docker 容器里加载模型并提供 gRPC 推理服务。
- E-07 验证 Kubernetes 能部署、伸缩和故障恢复这个推理服务。
- 真正给别人用时，不是让别人看 JSON，而是让别人运行服务，然后用 gRPC 客户端发送图片拿到 steering。

JSON 和 HTML 报告只是实验验收证据，证明服务确实可部署、可访问、可伸缩、可恢复。
