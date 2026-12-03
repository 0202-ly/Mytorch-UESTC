# E-07 Kubernetes 服务管理测试

本测试验证 DonkeyCar gRPC 推理服务在 Minikube Kubernetes 集群中的部署、访问、水平伸缩和故障恢复能力。

## 测试内容

- 使用 `deploy/k8s/e07-donkeycar-grpc.yaml` 创建 Deployment 和 Service。
- 初始部署 1 个 Pod，并通过 `kubectl port-forward` 从宿主机访问 gRPC 服务。
- 将 Deployment 从 1 个 Pod 扩展到 3 个 Pod。
- 在集群内部启动临时 client Pod，连续访问 Service，统计服务端日志中的 Pod 请求分布。
- 手动删除一个 Pod，等待 Deployment 自动重建并恢复到 3 个 Ready Pod。

## 运行命令

```powershell
python experiments\e07_kubernetes_service_management_test.py
```

如果镜像已经构建并加载到 Minikube，可跳过构建和加载：

```powershell
python experiments\e07_kubernetes_service_management_test.py --skip-build --skip-image-load
```

测试完成后如需自动删除 E-07 Deployment 和 Service：

```powershell
python experiments\e07_kubernetes_service_management_test.py --cleanup
```

## 输出结果

```text
results\e07_kubernetes_service_management_test\e07_kubernetes_report.json
results\e07_kubernetes_service_management_test\e07_kubernetes_report.html
```

HTML 报告为中文界面，包含部署状态、服务访问结果、3 Pod 伸缩结果、各 Pod 请求数和故障恢复结果。
