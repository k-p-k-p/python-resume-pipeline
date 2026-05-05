from __future__ import annotations

from typing import Any

from flask import Blueprint, jsonify, request, Response

from database.job_repository import JobRepository
from pipeline.ranking_pipeline import RankingPipeline
from pipeline.resume_pipeline import ResumePipeline


def build_routes_blueprint(
    resume_pipeline: ResumePipeline,
    ranking_pipeline: RankingPipeline,
    job_repository: JobRepository,
    embedding_model,
) -> Blueprint:
    bp = Blueprint('resume_ai_api', __name__)

    @bp.get('/')
    def api_home() -> Response:
        html = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Resume AI API</title>
  <style>
    body{font-family:system-ui,sans-serif;max-width:42rem;margin:2rem auto;padding:0 1rem;line-height:1.45}
    code{background:#f0f0f0;padding:.12em .4em;border-radius:4px}
    h1{font-size:1.35rem}
    ul{padding-left:1.2rem}
    a{color:#0b57d0}
  </style>
</head>
<body>
  <h1>resume_ai_service</h1>
  <p>You are hitting the Flask API. Useful links:</p>
  <ul>
    <li><a href="/health"><code>GET /health</code></a></li>
    <li><a href="/create_job/ml"><code>GET /create_job/ml</code></a> (hint JSON; use POST to create)</li>
    <li><a href="/create_job/ai"><code>GET /create_job/ai</code></a></li>
    <li><a href="/create_job/gen_ai"><code>GET /create_job/gen_ai</code></a></li>
  </ul>
  <p>Upload and ranking endpoints need <strong>POST</strong> (<code>/upload_resume</code>, <code>/rank_candidates</code>, etc.).</p>
</body>
</html>"""
        return Response(
            html,
            status=200,
            mimetype='text/html; charset=utf-8',
            headers={'Cache-Control': 'no-store'},
        )

    def create_job_json(*, job_category: str | None) -> tuple[Any, int]:
        payload = request.get_json(silent=True) or {}
        job_title = (payload.get('job_title') or '').strip()
        job_description = (payload.get('job_description') or '').strip()

        if not job_title or not job_description:
            return jsonify({'error': 'job_title and job_description are required'}), 400

        try:
            embedding = embedding_model.encode_job(job_title=job_title, job_description=job_description)
            saved = job_repository.create_job(
                job_title=job_title,
                job_description=job_description,
                embedding=embedding,
                job_category=job_category,
            )
            return jsonify(saved), 201
        except Exception as exc:
            return jsonify({'error': f'Failed to create job: {exc}'}), 500

    @bp.post('/upload_resume')
    def upload_resume() -> tuple[Any, int]:
        if 'file' not in request.files:
            return jsonify({'error': 'Missing file in form-data'}), 400

        file = request.files['file']
        if not file or not file.filename:
            return jsonify({'error': 'Empty file upload'}), 400

        candidate_name = request.form.get('candidate_name', '').strip() or None
        candidate_email = request.form.get('candidate_email', '').strip() or None

        try:
            saved_record = resume_pipeline.process_upload(
                filename=file.filename,
                file_bytes=file.read(),
                candidate_name=candidate_name,
                candidate_email=candidate_email,
            )
            return jsonify(saved_record), 201
        except ValueError as exc:
            return jsonify({'error': str(exc)}), 400
        except Exception as exc:
            return jsonify({'error': f'Failed to process resume: {exc}'}), 500

    def _typed_job_hint(category: str, aliases: list[str]) -> tuple[Any, int]:
        return (
            jsonify(
                {
                    'job_category': category,
                    'method': 'POST',
                    'content_type': 'application/json',
                    'body_fields': ['job_title', 'job_description'],
                    'alternate_paths': aliases,
                },
            ),
            200,
        )

    @bp.post('/create_job')
    def create_job() -> tuple[Any, int]:
        return create_job_json(job_category=None)

    # GET: JSON hint for browser/OpenAPI explorers; POST: create job.
    # Aliases (+ strict_slashes off in app) avoid 404 when a trailing slash is used.
    @bp.route('/create_job/ml', methods=['GET', 'POST'])
    @bp.route('/create_ml_job', methods=['GET', 'POST'])
    def create_ml_job() -> tuple[Any, int]:
        if request.method == 'GET':
            return _typed_job_hint('ml', ['/create_ml_job'])
        return create_job_json(job_category='ml')

    @bp.route('/create_job/ai', methods=['GET', 'POST'])
    @bp.route('/create_ai_job', methods=['GET', 'POST'])
    def create_ai_job() -> tuple[Any, int]:
        if request.method == 'GET':
            return _typed_job_hint('ai', ['/create_ai_job'])
        return create_job_json(job_category='ai')

    @bp.route('/create_job/gen_ai', methods=['GET', 'POST'])
    @bp.route('/create_gen_ai_job', methods=['GET', 'POST'])
    def create_gen_ai_job() -> tuple[Any, int]:
        if request.method == 'GET':
            return _typed_job_hint('gen_ai', ['/create_gen_ai_job'])
        return create_job_json(job_category='gen_ai')

    @bp.post('/rank_candidates')
    def rank_candidates() -> tuple[Any, int]:
        payload = request.get_json(silent=True) or {}
        job_id = (payload.get('job_id') or '').strip()
        top_k = int(payload.get('top_k', 10))

        if not job_id:
            return jsonify({'error': 'job_id is required'}), 400

        if top_k <= 0:
            return jsonify({'error': 'top_k must be greater than 0'}), 400

        try:
            response = ranking_pipeline.rank_candidates(job_id=job_id, top_k=top_k)
            return jsonify(response), 200
        except LookupError as exc:
            return jsonify({'error': str(exc)}), 404
        except Exception as exc:
            return jsonify({'error': f'Failed to rank candidates: {exc}'}), 500

    return bp
