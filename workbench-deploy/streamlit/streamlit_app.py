import requests
import streamlit as st

MODELS = {"detect": "yolo11n.pt", "segment": "yolov8s-seg.pt",
          "obb": "yolo11n-obb.pt", "classify": "yolo11n-cls.pt"}

st.set_page_config(page_title="多人训练工作台")
st.title("多人训练工作台")
account = st.text_input("邀请账号").strip()
password = st.text_input("密码", type="password")
if not account or not password:
    st.stop()
try:
    base = st.secrets["workspaces"][account].rstrip("/")
except (KeyError, FileNotFoundError):
    st.error("账号未配置，请联系工作台管理员。")
    st.stop()
if not base.startswith("https://") and not base.startswith("http://127.0.0.1:"):
    st.error("远程工作台必须使用 HTTPS。")
    st.stop()


def api(method, path, *, binary=False, **kwargs):
    try:
        response = requests.request(method, f"{base}/api/{path}", auth=(account, password),
                                    timeout=(5, 90), allow_redirects=False, **kwargs)
        if not response.ok:
            st.error(f"工作台请求失败（HTTP {response.status_code}）。")
            st.stop()
        return response.content if binary else response.json()
    except (requests.RequestException, ValueError):
        st.error("无法连接训练后端，请确认工作台在线。")
        st.stop()


page = st.sidebar.radio("功能", ["导入数据集", "训练任务", "下载模型"])
datasets = api("GET", "datasets")
if page == "导入数据集":
    with st.form("import_dataset"):
        name = st.text_input("数据集名称")
        task = st.selectbox("任务类型", list(MODELS))
        archive = st.file_uploader("YOLO 数据集 ZIP（最多 50 MB，包含训练和验证划分）", type=["zip"], max_upload_size=50)
        if st.form_submit_button("导入"):
            if not archive or not name.strip():
                st.warning("请输入名称并选择 ZIP 文件。")
            else:
                result = api("POST", "datasets/import/yolo", data={"name": name.strip(), "task_type": task},
                             files={"file": (archive.name, archive, "application/zip")})
                st.success(f"已导入 {result['imported_images']} 张图片。")
    st.table([{"名称": d["name"], "类型": d["task_type"]} for d in datasets])
elif page == "训练任务":
    if datasets:
        by_id = {d["id"]: d for d in datasets}
        with st.form("new_task"):
            dataset_id = st.selectbox("数据集", list(by_id), format_func=lambda key: by_id[key]["name"])
            epochs = st.number_input("训练轮数", min_value=1, max_value=50, value=10)
            if st.form_submit_button("加入训练队列"):
                dataset = by_id[dataset_id]
                api("POST", "training/tasks", json={"dataset_id": dataset_id, "task_type": dataset["task_type"],
                    "model": MODELS[dataset["task_type"]], "epochs": epochs, "batch_size": 4,
                    "workers": 0, "device": "cpu"})
                st.success("任务已提交。")
    else:
        st.info("请先导入数据集。")
    st.button("刷新任务")
    st.table([{"任务": t["name"], "状态": t["status"], "轮数": t["epochs"]}
              for t in api("GET", "training/tasks")["items"]])
else:
    models = api("GET", "models")["items"]
    if not models:
        st.info("训练完成后，模型会显示在这里。")
    for model in models:
        st.write(model["name"])
        if st.button("准备下载", key=model["id"]):
            content = api("GET", f"models/{model['id']}/download", binary=True)
            st.download_button("保存模型", content, file_name=f"model.{model.get('format', 'pt')}")
