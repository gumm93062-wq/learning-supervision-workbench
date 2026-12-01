# Streamlit 多人训练入口

Community Cloud 的入口文件为 `streamlit_app.py`。仅将本目录发布到演示仓库。训练后端继续使用独立的访客实例和 HTTPS 登录代理，每位受邀用户对应一个实例。密码由代理校验。

在 Community Cloud 的应用 Secrets 中配置账号与访客后端的映射：

```toml
[workspaces]
alice = "https://alice.example.com"
```

此地址必须能从云端访问，不能使用本机回环地址或只在私有网络中可用的地址。初次试用用虚构或公开许可的数据。保留现有本机工作台用于标注和训练管理。
