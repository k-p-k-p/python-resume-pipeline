import logging
import os

from dotenv import load_dotenv
from flask import Flask

from api.routes import build_routes_blueprint
from ai.embedding_model import EmbeddingModel
from database.job_repository import JobRepository
from database.mongo_client import MongoDBClient
from database.resume_repository import ResumeRepository
from nlp.skills_extractor import SkillsExtractor
from parsers.resume_parser import ResumeParser
from pipeline.ranking_pipeline import RankingPipeline
from pipeline.resume_pipeline import ResumePipeline
from preprocessing.text_cleaner import TextCleaner
from ranking.ranking_engine import RankingEngine
from similarity.cosine_similarity import CosineSimilarityService


def create_app() -> Flask:
    load_dotenv()
    logging.basicConfig(level=os.getenv('LOG_LEVEL', 'INFO'))

    mongo_uri = os.getenv('MONGO_URI', 'mongodb://localhost:27017')
    mongo_db_name = os.getenv('MONGO_DB_NAME', 'resume_ai')
    model_name = os.getenv('EMBEDDING_MODEL_NAME', 'all-MiniLM-L6-v2')

    mongo_client = MongoDBClient(uri=mongo_uri, db_name=mongo_db_name)
    embedding_model = EmbeddingModel(model_name=model_name)

    resume_repo = ResumeRepository(db_client=mongo_client)
    job_repo = JobRepository(db_client=mongo_client)

    resume_parser = ResumeParser()
    text_cleaner = TextCleaner()
    skills_extractor = SkillsExtractor(skills_file_path='data/skills.json')
    cosine_similarity = CosineSimilarityService()
    ranking_engine = RankingEngine(similarity_service=cosine_similarity)

    resume_pipeline = ResumePipeline(
        parser=resume_parser,
        cleaner=text_cleaner,
        skills_extractor=skills_extractor,
        embedding_model=embedding_model,
        resume_repository=resume_repo,
    )

    ranking_pipeline = RankingPipeline(
        job_repository=job_repo,
        resume_repository=resume_repo,
        embedding_model=embedding_model,
        ranking_engine=ranking_engine,
    )

    app = Flask(__name__)
    app.url_map.strict_slashes = False
    routes_bp = build_routes_blueprint(
        resume_pipeline=resume_pipeline,
        ranking_pipeline=ranking_pipeline,
        job_repository=job_repo,
        embedding_model=embedding_model,
    )
    app.register_blueprint(routes_bp)

    @app.get('/health')
    def health() -> tuple[dict, int]:
        return {'status': 'ok'}, 200

    return app


if __name__ == '__main__':
    application = create_app()
    application.run(host='0.0.0.0', port=int(os.getenv('PORT', '5000')), debug=False)
