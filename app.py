"""
金融智能问答助手 - 基于RAG的Streamlit聊天界面
对应简历：全栈开发与业务逻辑实现
运行方式: streamlit run app.py
"""
import streamlit as st
from rag.vector_store import VectorStore
from rag.pipeline import RAGPipeline
from config import VLLM_MODEL_NAME, VLLM_API_BASE, TOP_K, TEMPERATURE


# 页面配置
st.set_page_config(
    page_title="金融智能问答助手",
    page_icon="🏦",
    layout="wide"
)


# 初始化组件 (使用缓存避免重复加载)
@st.cache_resource
def get_rag_pipeline():
    """初始化RAG流水线（Embedding模型 + 向量数据库 + LLM客户端）"""
    vs = VectorStore()
    return RAGPipeline(vs)


@st.cache_resource
def get_vector_store():
    """获取向量数据库实例"""
    return VectorStore()


# 尝试初始化
try:
    rag = get_rag_pipeline()
    vs = get_vector_store()
    init_error = None
except Exception as e:
    rag = None
    vs = None
    init_error = str(e)


# 初始化会话状态
if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_sources" not in st.session_state:
    st.session_state.last_sources = []


# 侧边栏
with st.sidebar:
    st.header("🏦 金融智能问答助手")
    st.caption("基于RAG技术的银行知识库问答系统")

    st.divider()

    # 知识库状态
    st.header("📊 知识库状态")
    if vs:
        stats = vs.get_stats()
        st.write(f"**向量总数**: {stats['total_vectors']}")
        st.write(f"**集合名称**: {stats['collection_name']}")
        if stats['total_vectors'] == 0:
            st.warning("知识库为空! 请先运行 build_knowledge_base.py 构建知识库")
    else:
        st.error(f"初始化失败: {init_error}")

    st.divider()

    # 模型配置
    st.header("⚙️ 模型配置")
    st.write(f"**LLM**: {VLLM_MODEL_NAME}")
    st.write(f"**API**: {VLLM_API_BASE}")
    top_k = st.slider("检索文档数 (Top K)", 1, 10, TOP_K, 1)

    st.divider()

    if st.button("🗑️ 清空对话", use_container_width=True):
        st.session_state.messages = []
        st.session_state.last_sources = []
        st.rerun()


# 主标题
st.title("🏦 金融智能问答助手")
st.caption(f"基于 {VLLM_MODEL_NAME} + RAG 检索增强生成 | 本地化私有部署")


# 显示历史消息
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# 聊天输入
if prompt := st.chat_input("请输入您的金融业务问题..."):
    if not rag or not vs:
        st.error(f"系统初始化失败: {init_error}")
        st.stop()

    stats = vs.get_stats()
    if stats['total_vectors'] == 0:
        st.error("知识库为空！请先在服务器上运行: python build_knowledge_base.py")
        st.stop()

    # 添加用户消息
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # RAG检索 + 生成
    with st.chat_message("assistant"):
        # 先显示检索状态
        status_container = st.container()
        with status_container:
            with st.spinner("正在检索知识库..."):
                pass

        # 流式输出
        message_placeholder = st.empty()
        full_response = ""
        search_results = []

        try:
            for event_type, data in rag.ask_stream(prompt, top_k=top_k):
                if event_type == 'search':
                    search_results = data
                    # 显示检索到的参考来源
                    if search_results:
                        sources_text = "📚 **参考来源**: " + " | ".join(
                            [f"{r['metadata'].get('source', '未知')}" for r in search_results]
                        )
                        with status_container:
                            st.info(sources_text)
                elif event_type == 'token':
                    full_response += data
                    message_placeholder.markdown(full_response + "▌")
                elif event_type == 'done':
                    message_placeholder.markdown(full_response)

        except Exception as e:
            full_response = f"❌ 生成失败: {str(e)}"
            message_placeholder.markdown(full_response)

        # 展开查看参考文档详情
        if search_results:
            with st.expander("📖 查看参考文档详情"):
                for i, result in enumerate(search_results, 1):
                    st.markdown(f"**参考文档 {i}** | 来源: {result['metadata'].get('source', '未知')} | 章节: {result['metadata'].get('section', '未知')}")
                    st.text(result['text'][:300] + "..." if len(result['text']) > 300 else result['text'])
                    st.divider()

        st.session_state.messages.append({"role": "assistant", "content": full_response})
        st.session_state.last_sources = search_results
