from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Filter, FieldCondition, MatchValue
from typing import List, Dict, Any, Optional
import numpy as np
import logging
import uuid

logger = logging.getLogger(__name__)

class VectorStore:
    """Qdrant 벡터 데이터베이스 관리 클래스"""
    
    def __init__(self, collection_name: str = "documents", host: str = "localhost", port: int = 6333):
        """
        Args:
            collection_name: 컬렉션 이름
            host: Qdrant 서버 호스트
            port: Qdrant 서버 포트
        """
        self.collection_name = collection_name
        self.client = QdrantClient(host=host, port=port)
        
        # 컬렉션이 없으면 생성
        self._ensure_collection_exists()
        
    def _ensure_collection_exists(self):
        """컬렉션이 존재하는지 확인하고 없으면 생성"""
        try:
            collections = self.client.get_collections()
            collection_names = [col.name for col in collections.collections]
            
            if self.collection_name not in collection_names:
                logger.info(f"컬렉션 생성 중: {self.collection_name}")
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=1024,  # BGE-M3 모델의 임베딩 차원
                        distance=Distance.COSINE
                    )
                )
                logger.info(f"컬렉션 생성 완료: {self.collection_name}")
            else:
                logger.info(f"기존 컬렉션 사용: {self.collection_name}")
                
        except Exception as e:
            logger.error(f"컬렉션 확인/생성 실패: {e}")
            raise
    
    def add_documents(self, documents: List[Dict[str, Any]], embeddings: List[np.ndarray]) -> None:
        """문서들과 임베딩을 벡터 스토어에 추가"""
        if len(documents) != len(embeddings):
            raise ValueError("문서와 임베딩의 개수가 일치하지 않습니다.")
        
        if not documents:
            return
            
        try:
            # 포인트 구조 생성
            points = []
            for doc, embedding in zip(documents, embeddings):
                point = PointStruct(
                    id=str(uuid.uuid4()),
                    vector=embedding.tolist(),
                    payload={
                        "document_id": doc["id"],
                        "content": doc["content"],
                        "metadata": doc["metadata"]
                    }
                )
                points.append(point)
            
            # 벡터 스토어에 추가
            self.client.upsert(
                collection_name=self.collection_name,
                points=points
            )
            
            logger.info(f"{len(points)}개의 문서가 벡터 스토어에 추가되었습니다.")
            
        except Exception as e:
            logger.error(f"문서 추가 실패: {e}")
            raise
    
    def search(self, query_embedding: np.ndarray, top_k: int = 5, 
               score_threshold: Optional[float] = None) -> List[Dict[str, Any]]:
        """쿼리 임베딩과 유사한 문서들을 검색"""
        try:
            # 검색 파라미터 설정
            search_params = {
                "collection_name": self.collection_name,
                "query_vector": query_embedding.tolist(),
                "limit": top_k,
                "with_payload": True
            }
            
            if score_threshold is not None:
                search_params["score_threshold"] = score_threshold
            
            # 검색 실행
            search_result = self.client.search(**search_params)
            
            # 결과 변환
            results = []
            for scored_point in search_result:
                result = {
                    "id": scored_point.id,
                    "score": scored_point.score,
                    "content": scored_point.payload["content"],
                    "metadata": scored_point.payload["metadata"]
                }
                results.append(result)
            
            return results
            
        except Exception as e:
            logger.error(f"검색 실패: {e}")
            raise
    
    def list_documents(self, limit: int = 100) -> List[Dict[str, Any]]:
        """저장된 문서 목록 조회"""
        try:
            # 모든 포인트 조회
            points = self.client.scroll(
                collection_name=self.collection_name,
                limit=limit,
                with_payload=True
            )[0]
            
            documents = []
            for point in points:
                doc = {
                    "id": point.id,
                    "content": point.payload["content"],
                    "metadata": point.payload["metadata"]
                }
                documents.append(doc)
            
            return documents
            
        except Exception as e:
            logger.error(f"문서 목록 조회 실패: {e}")
            raise
    
    def delete_document(self, document_id: str) -> bool:
        """특정 문서 삭제"""
        try:
            # 문서 ID로 필터링하여 삭제
            filter_condition = Filter(
                must=[
                    FieldCondition(
                        key="document_id",
                        match=MatchValue(value=document_id)
                    )
                ]
            )
            
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=filter_condition
            )
            
            logger.info(f"문서 삭제 완료: {document_id}")
            return True
            
        except Exception as e:
            logger.error(f"문서 삭제 실패 {document_id}: {e}")
            return False
    
    def delete_collection(self) -> bool:
        """컬렉션 전체 삭제"""
        try:
            self.client.delete_collection(self.collection_name)
            logger.info(f"컬렉션 삭제 완료: {self.collection_name}")
            return True
            
        except Exception as e:
            logger.error(f"컬렉션 삭제 실패: {e}")
            return False
    
    def get_collection_info(self) -> Dict[str, Any]:
        """컬렉션 정보 조회"""
        try:
            info = self.client.get_collection(self.collection_name)
            return {
                "name": info.name,
                "vectors_count": info.vectors_count,
                "points_count": info.points_count,
                "segments_count": info.segments_count,
                "config": {
                    "vector_size": info.config.params.vectors.size,
                    "distance": info.config.params.vectors.distance
                }
            }
            
        except Exception as e:
            logger.error(f"컬렉션 정보 조회 실패: {e}")
            raise 