"""融合稠密检索与生成式召回的商品推荐系统。

两路召回在同一 Retriever 契约下产出 item 排序,由同一套全库评测协议度量。

分层(单向):config → {retrieval, sid, evaluation};retrieval → sid;sid 不依赖上层。
"""
from hybrid_rec.retrieval.base import PAD_ITEM, RetrievalResult, Retriever

__all__ = ["Retriever", "RetrievalResult", "PAD_ITEM"]
__version__ = "0.1.0"
