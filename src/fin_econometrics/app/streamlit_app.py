"""Entry script of the workbench: page list and page title."""

import matplotlib as mpl
import streamlit as st

mpl.use("Agg")
st.set_page_config(page_title="金融计量研究工作台", page_icon=":material/analytics:")

page = st.navigation(
    [
        st.Page(
            "app_pages/data.py",
            title="数据",
            icon=":material/table_view:",
            help="上传、检查和处理数据",
            default=True,
        ),
        st.Page(
            "app_pages/descriptive.py",
            title="描述统计",
            icon=":material/bar_chart:",
            help="均值、相关系数和分布",
        ),
        st.Page(
            "app_pages/regression.py",
            title="回归",
            icon=":material/functions:",
            help="OLS 与面板固定效应",
        ),
        st.Page(
            "app_pages/did.py",
            title="双重差分",
            icon=":material/call_split:",
            help="政策评估的四种 DID 方法",
        ),
        st.Page(
            "app_pages/log.py",
            title="运行记录",
            icon=":material/history:",
            help="所有运行过的设定及其比较",
        ),
    ],
    position="top",
)
st.title(page.title)
page.run()
