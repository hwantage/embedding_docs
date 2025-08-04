#!/usr/bin/env python3
"""
문서 유사도 검출 프로그램 사용 예제
"""

import os
from pathlib import Path
from main import DocumentSimilarityDetector

def create_sample_documents():
    """테스트용 샘플 문서 생성"""
    sample_dir = Path("sample_documents")
    sample_dir.mkdir(exist_ok=True)
    
    # 샘플 텍스트 파일들 생성
    documents = {
        "ai_research.txt": """
인공지능 연구의 최신 동향
머신러닝과 딥러닝 기술이 빠르게 발전하고 있습니다.
자연어 처리, 컴퓨터 비전, 강화학습 분야에서 혁신적인 성과가 나타나고 있습니다.
AI 모델의 크기와 성능이 지속적으로 향상되고 있습니다.
""",
        "machine_learning.txt": """
머신러닝 기초
머신러닝은 데이터로부터 패턴을 학습하는 기술입니다.
지도학습, 비지도학습, 강화학습의 세 가지 주요 카테고리가 있습니다.
알고리즘으로는 선형회귀, 결정트리, 랜덤포레스트, SVM 등이 있습니다.
""",
        "deep_learning.txt": """
딥러닝 개요
딥러닝은 인공신경망을 기반으로 한 머신러닝 기법입니다.
CNN, RNN, Transformer 등의 아키텍처가 널리 사용됩니다.
GPU 가속을 통해 대용량 데이터 처리와 복잡한 모델 학습이 가능합니다.
""",
        "data_science.txt": """
데이터 사이언스 입문
데이터 사이언스는 데이터를 분석하여 인사이트를 도출하는 분야입니다.
통계학, 프로그래밍, 도메인 지식이 결합된 학제간 분야입니다.
데이터 수집, 전처리, 분석, 시각화, 모델링의 과정을 포함합니다.
""",
        "unrelated_topic.txt": """
요리 레시피
오늘은 간단한 파스타 요리를 만들어보겠습니다.
면을 삶고, 올리브오일로 마늘을 볶은 후 파스타를 넣어 볶습니다.
소금과 후추로 간을 맞추고 파마산 치즈를 뿌려 완성합니다.
"""
    }
    
    # 대용량 문서 생성 (전처리 테스트용)
    large_content = """
대용량 문서 테스트를 위한 긴 텍스트입니다.

인공지능과 머신러닝에 대한 상세한 설명

1. 인공지능의 정의
인공지능(Artificial Intelligence, AI)은 인간의 학습능력과 추론능력, 지각능력, 자연언어의 이해능력 등을 컴퓨터 프로그램으로 실현한 기술입니다. 

2. 머신러닝의 개념
머신러닝은 인공지능의 한 분야로, 컴퓨터가 데이터로부터 패턴을 학습하여 예측이나 분류를 수행하는 기술입니다.

3. 딥러닝의 발전
딥러닝은 머신러닝의 하위 분야로, 인공신경망을 기반으로 한 학습 방법입니다. 특히 다층 퍼셉트론과 역전파 알고리즘의 발전으로 성능이 크게 향상되었습니다.

4. 자연어 처리
자연어 처리(Natural Language Processing, NLP)는 인간의 언어를 컴퓨터가 이해하고 처리할 수 있도록 하는 기술입니다. 최근에는 트랜스포머 아키텍처와 BERT, GPT 등의 모델이 혁신적인 성과를 보여주고 있습니다.

5. 컴퓨터 비전
컴퓨터 비전은 컴퓨터가 디지털 이미지나 비디오로부터 고차원적인 정보를 추출하고 이해하는 기술입니다. CNN(Convolutional Neural Network)이 이 분야에서 핵심적인 역할을 하고 있습니다.

6. 강화학습
강화학습은 에이전트가 환경과 상호작용하며 보상을 최대화하는 행동을 학습하는 방법입니다. 알파고와 같은 게임 AI에서 성공적인 결과를 보여주었습니다.

7. AI 윤리와 사회적 영향
인공지능의 발전과 함께 윤리적 문제와 사회적 영향에 대한 논의가 활발해지고 있습니다. 편향성, 투명성, 책임성 등의 문제를 해결하는 것이 중요합니다.

8. 미래 전망
인공지능 기술은 의료, 교육, 교통, 금융 등 다양한 분야에서 혁신을 가져올 것으로 예상됩니다. 하지만 인간과 AI의 협력이 핵심이 될 것입니다.

이 문서는 대용량 문서 처리 테스트를 위해 작성되었으며, 인공지능과 머신러닝에 대한 포괄적인 내용을 담고 있습니다. 실제 사용 시에는 더 많은 내용이 포함될 수 있습니다.

추가적인 내용들...

머신러닝 알고리즘의 종류:
- 지도학습: 선형회귀, 로지스틱 회귀, 서포트 벡터 머신, 랜덤 포레스트
- 비지도학습: K-means 클러스터링, 주성분 분석, 오토인코더
- 강화학습: Q-러닝, 정책 그래디언트, 액터-크리틱

딥러닝 프레임워크:
- TensorFlow: 구글이 개발한 오픈소스 머신러닝 라이브러리
- PyTorch: 페이스북이 개발한 딥러닝 프레임워크
- Keras: 고수준 신경망 API

데이터 전처리 기법:
- 정규화: 데이터를 특정 범위로 스케일링
- 표준화: 평균을 0, 표준편차를 1로 변환
- 원-핫 인코딩: 범주형 변수를 수치형으로 변환

모델 평가 지표:
- 분류: 정확도, 정밀도, 재현율, F1 점수
- 회귀: 평균 제곱 오차, 평균 절대 오차, R² 점수

하이퍼파라미터 튜닝:
- 그리드 서치: 모든 조합을 시도
- 랜덤 서치: 무작위로 조합 선택
- 베이지안 최적화: 확률적 모델 기반 최적화

앙상블 방법:
- 배깅: 부트스트랩 샘플링으로 여러 모델 생성
- 부스팅: 순차적으로 모델을 개선
- 스태킹: 여러 모델의 예측을 조합

이러한 내용들이 계속해서 반복되면서 문서의 길이가 늘어나게 됩니다. 실제 대용량 문서에서는 이러한 내용들이 수백 페이지에 걸쳐 상세하게 기술되어 있을 것입니다.

각 섹션마다 더 구체적인 예시와 코드, 수식, 도표 등이 포함되어 문서의 복잡성과 정보량이 증가하게 됩니다. 이러한 대용량 문서를 효과적으로 처리하고 분석하는 것이 현대 AI 시스템의 중요한 과제입니다.

문서의 구조와 형식도 다양하게 나타날 수 있습니다. 표, 리스트, 인용문, 각주, 참고문헌 등이 포함되어 텍스트 추출과 전처리 과정에서 이러한 구조적 정보를 보존하는 것이 중요합니다.

또한 다국어 문서의 경우 한국어, 영어, 중국어 등 다양한 언어가 혼재되어 있을 수 있으며, 각 언어별로 적절한 처리 방법을 적용해야 합니다.

문서의 품질도 중요한 고려사항입니다. OCR로 스캔된 문서, 손으로 작성된 메모, 웹에서 복사한 텍스트 등 다양한 출처의 문서가 있을 수 있으며, 각각에 대해 적절한 전처리 기법을 적용해야 합니다.

시간적 정보도 중요한 요소입니다. 문서가 작성된 시점, 수정된 시점, 버전 정보 등이 포함되어 있을 수 있으며, 이러한 메타데이터를 활용하여 더 정확한 분석을 수행할 수 있습니다.

도메인별 특수성도 고려해야 합니다. 의료 문서, 법률 문서, 기술 문서, 학술 논문 등 각 도메인마다 고유한 용어와 표현이 있으며, 이를 이해하고 처리하는 것이 중요합니다.

보안과 개인정보 보호도 중요한 이슈입니다. 민감한 정보가 포함된 문서를 처리할 때는 적절한 암호화와 접근 제어가 필요합니다.

성능 최적화도 중요한 고려사항입니다. 대용량 문서를 효율적으로 처리하기 위해서는 병렬 처리, 분산 처리, 캐싱 등의 기법을 활용해야 합니다.

사용자 인터페이스도 중요합니다. 복잡한 분석 결과를 직관적으로 이해할 수 있도록 시각화하고, 사용자가 쉽게 조작할 수 있는 인터페이스를 제공해야 합니다.

지속적인 개선과 업데이트도 필요합니다. 새로운 알고리즘과 기법이 계속 개발되고 있으므로, 시스템을 지속적으로 업데이트하고 개선해야 합니다.

이러한 모든 요소들을 종합적으로 고려하여 대용량 문서 처리 시스템을 구축하고 운영하는 것이 현대 AI 시스템의 핵심 과제입니다.

""" * 50  # 50번 반복하여 대용량 문서 생성
    
    documents["large_document.txt"] = large_content
    
    for filename, content in documents.items():
        file_path = sample_dir / filename
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content.strip())
    
    print(f"샘플 문서들이 {sample_dir} 폴더에 생성되었습니다.")
    return sample_dir

def main():
    """메인 예제 실행"""
    print("=== 문서 유사도 검출 프로그램 예제 ===\n")
    
    # 1. 샘플 문서 생성
    sample_dir = create_sample_documents()
    
    # 2. 문서 유사도 검출기 초기화
    print("문서 유사도 검출기 초기화 중...")
    detector = DocumentSimilarityDetector()
    
    # 3. 문서 임베딩
    print("\n문서 임베딩 중...")
    detector.embed_documents(str(sample_dir))
    
    # 4. 저장된 문서 목록 확인
    print("\n저장된 문서 목록:")
    documents = detector.list_stored_documents()
    for i, doc in enumerate(documents, 1):
        print(f"{i}. {doc['metadata']['filename']}")
    
    # 5. 유사 문서 검색 테스트
    print("\n=== 유사 문서 검색 테스트 ===")
    
    # AI 관련 문서로 검색
    query_file = sample_dir / "ai_research.txt"
    print(f"\n'{query_file.name}'와 유사한 문서들:")
    similar_docs = detector.find_similar_documents(str(query_file), top_k=3)
    
    for i, doc in enumerate(similar_docs, 1):
        print(f"{i}. {doc['metadata']['filename']} (유사도: {doc['score']:.4f})")
        
        # 처리 통계 정보 표시 (대용량 문서의 경우)
        if 'processing_stats' in doc['metadata']:
            stats = doc['metadata']['processing_stats']
            if stats and stats.get('truncation_ratio', 0) > 0:
                print(f"   - 원본: {stats.get('raw_text_length', 0):,}자 → 처리: {stats.get('processed_text_length', 0):,}자")
                print(f"   - 자르기 비율: {stats.get('truncation_ratio', 0):.2%}")
    
    # 머신러닝 관련 문서로 검색
    query_file = sample_dir / "machine_learning.txt"
    print(f"\n'{query_file.name}'와 유사한 문서들:")
    similar_docs = detector.find_similar_documents(str(query_file), top_k=3)
    
    for i, doc in enumerate(similar_docs, 1):
        print(f"{i}. {doc['metadata']['filename']} (유사도: {doc['score']:.4f})")
        
        # 처리 통계 정보 표시 (대용량 문서의 경우)
        if 'processing_stats' in doc['metadata']:
            stats = doc['metadata']['processing_stats']
            if stats and stats.get('truncation_ratio', 0) > 0:
                print(f"   - 원본: {stats.get('raw_text_length', 0):,}자 → 처리: {stats.get('processed_text_length', 0):,}자")
                print(f"   - 자르기 비율: {stats.get('truncation_ratio', 0):.2%}")
    
    # 요리 관련 문서로 검색 (관련성 낮음)
    query_file = sample_dir / "unrelated_topic.txt"
    print(f"\n'{query_file.name}'와 유사한 문서들:")
    similar_docs = detector.find_similar_documents(str(query_file), top_k=3)
    
    for i, doc in enumerate(similar_docs, 1):
        print(f"{i}. {doc['metadata']['filename']} (유사도: {doc['score']:.4f})")
        
        # 처리 통계 정보 표시 (대용량 문서의 경우)
        if 'processing_stats' in doc['metadata']:
            stats = doc['metadata']['processing_stats']
            if stats and stats.get('truncation_ratio', 0) > 0:
                print(f"   - 원본: {stats.get('raw_text_length', 0):,}자 → 처리: {stats.get('processed_text_length', 0):,}자")
                print(f"   - 자르기 비율: {stats.get('truncation_ratio', 0):.2%}")
    
    # 6. 대용량 문서 처리 테스트
    print("\n=== 대용량 문서 처리 테스트 ===")
    large_doc_path = sample_dir / "large_document.txt"
    if large_doc_path.exists():
        print(f"\n대용량 문서 '{large_doc_path.name}' 처리 테스트:")
        
        # 처리 통계 확인
        stats = detector.doc_processor.get_processing_stats(large_doc_path)
        if stats:
            print(f"   파일 크기: {stats['file_size_mb']:.2f} MB")
            print(f"   원본 텍스트: {stats['raw_text_length']:,}자")
            print(f"   처리 후 텍스트: {stats['processed_text_length']:,}자")
            print(f"   자르기 비율: {stats['truncation_ratio']:.2%}")
            print(f"   예상 페이지 수: {stats['estimated_pages']:,}페이지")
        
        # 대용량 문서로 검색 테스트
        print(f"\n대용량 문서로 유사한 문서 검색:")
        similar_docs = detector.find_similar_documents(str(large_doc_path), top_k=3)
        
        for i, doc in enumerate(similar_docs, 1):
            print(f"{i}. {doc['metadata']['filename']} (유사도: {doc['score']:.4f})")
    
    print("\n=== 예제 완료 ===")
    print("실제 사용 시에는 다음과 같이 명령행에서 실행하세요:")
    print("python main.py --mode embed --documents-dir /path/to/documents")
    print("python main.py --mode search --query-file /path/to/query_document.pdf")

if __name__ == "__main__":
    main() 