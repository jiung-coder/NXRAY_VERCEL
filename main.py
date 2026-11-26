import os
import base64
import hashlib
import hmac
import json
import re
import time
import secrets
from pathlib import Path

import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, UploadFile, File, Response, Request
from pydantic import BaseModel

# ==========================================
# 1. 환경설정 및 공유 비밀번호 인증
# ==========================================

load_dotenv(Path(__file__).with_name(".env"))

SESSION_COOKIE_NAME = "xray_session"
SESSION_MAX_AGE = 8 * 60 * 60  # 8시간
COOKIE_SECURE = os.getenv("XRAY_COOKIE_SECURE", "true").lower() == "true"

app = FastAPI(
    title="공공콘텐츠_XRAY API",
    version="1.2.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None
)


class LoginRequest(BaseModel):
    password: str


def _session_secret():
    secret = os.getenv("XRAY_SESSION_SECRET", "")
    if len(secret) < 32:
        raise HTTPException(
            status_code=503,
            detail="서버 인증 설정이 완료되지 않았습니다. 관리자에게 문의하세요."
        )
    return secret.encode("utf-8")


def _encode(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).decode("ascii").rstrip("=")


def _create_session_token() -> str:
    payload = f"{int(time.time())}.{secrets.token_urlsafe(18)}"
    signature = hmac.new(_session_secret(), payload.encode("utf-8"), hashlib.sha256).digest()
    return _encode(payload.encode("utf-8")) + "." + _encode(signature)


def _valid_session(token: str | None) -> bool:
    if not token:
        return False
    try:
        encoded_payload, supplied_signature = token.split(".", 1)
        padding = "=" * (-len(encoded_payload) % 4)
        payload_bytes = base64.urlsafe_b64decode(encoded_payload + padding)
        payload = payload_bytes.decode("utf-8")
        timestamp_text, nonce = payload.split(".", 1)
        timestamp = int(timestamp_text)
        if not nonce or timestamp > int(time.time()) + 60:
            return False
        if int(time.time()) - timestamp > SESSION_MAX_AGE:
            return False
        expected = _encode(hmac.new(_session_secret(), payload_bytes, hashlib.sha256).digest())
        return hmac.compare_digest(expected, supplied_signature)
    except (ValueError, TypeError, UnicodeDecodeError, HTTPException):
        return False


@app.middleware("http")
async def require_shared_password(request, call_next):
    public_paths = {
        "/api/auth/login",
        "/api/auth/status",
        "/api/auth/logout"
    }
    if request.url.path not in public_paths:
        if not _valid_session(request.cookies.get(SESSION_COOKIE_NAME)):
            return Response(
                content=json.dumps({"detail": "로그인이 필요합니다."}, ensure_ascii=False),
                status_code=401,
                media_type="application/json"
            )
    return await call_next(request)


@app.post("/api/auth/login")
def auth_login(request: LoginRequest, response: Response):
    configured_password = os.getenv("XRAY_SHARED_PASSWORD", "")
    if not configured_password or len(configured_password) < 12:
        raise HTTPException(
            status_code=503,
            detail="관리자 인증 설정이 완료되지 않았습니다."
        )
    if not hmac.compare_digest(request.password, configured_password):
        raise HTTPException(status_code=401, detail="비밀번호가 올바르지 않습니다.")

    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=_create_session_token(),
        max_age=SESSION_MAX_AGE,
        httponly=True,
        secure=COOKIE_SECURE,
        samesite="strict",
        path="/"
    )
    return {"status": "success", "message": "로그인되었습니다."}


@app.get("/api/auth/status")
def auth_status(request: Request):
    authenticated = _valid_session(request.cookies.get(SESSION_COOKIE_NAME))
    return {"authenticated": authenticated}


@app.post("/api/auth/logout")
def auth_logout(response: Response):
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        path="/",
        httponly=True,
        secure=COOKIE_SECURE,
        samesite="strict"
    )
    return {"status": "success", "message": "로그아웃되었습니다."}


class TextRequest(BaseModel):
    message: str

class CrossAnalysisRequest(BaseModel):
    gemini_analysis: str
    exaone_analysis: str
    confirmed_ocr_text: str = ''

def ask_exaone(system_prompt, user_message):
    """
    EXAONE 단독 분석 함수.
    불필요한 이어쓰기 요청을 제거하고, 한 번의 짧은 응답으로 분석합니다.
    응답이 일부 생성된 상태에서 토큰 한도에 도달하면 부분 결과를 반환합니다.
    """
    api_key = os.getenv('EXAONE_API_KEY')
    if not api_key:
        raise HTTPException(status_code=500, detail='EXAONE_API_KEY가 설정되지 않았습니다.')
    url = 'https://api.exaone.ai/v1/chat/completions'
    headers = {'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'}
    messages = [{'role': 'system', 'content': system_prompt}, {'role': 'user', 'content': user_message}]
    try:
        response = requests.post(url, headers=headers, json={'model': 'k-exaone_v2.5', 'messages': messages, 'max_tokens': 6000, 'reasoning_effort': 'low', 'temperature': 0.3, 'top_p': 0.9, 'stream': False}, timeout=180)
        response.raise_for_status()
        data = response.json()
        choices = data.get('choices', [])
        if not choices:
            raise HTTPException(status_code=502, detail='EXAONE 응답에 choices가 없습니다.')
        choice = choices[0]
        message = choice.get('message', {})
        content = message.get('content', '')
        if isinstance(content, list):
            content = '\n'.join((str(item.get('text', item)) if isinstance(item, dict) else str(item) for item in content))
        answer = str(content or '').strip()
        finish_reason = str(choice.get('finish_reason', 'unknown')).lower()
        usage = data.get('usage', {})
        pass
        if not answer:
            raise HTTPException(status_code=502, detail='EXAONE이 답변 문장을 생성하지 못했습니다. 추론 토큰이 출력 한도를 모두 사용했을 가능성이 있습니다.')
        incomplete = finish_reason in ('length', 'max_tokens', 'max_output_tokens')
        if incomplete:
            answer += '\n\n※ EXAONE 응답이 출력 한도에 도달해 일부만 생성되었습니다. 아래 내용은 미완성 결과일 수 있으므로 담당자 확인이 필요합니다.'
        return (answer, not incomplete)
    except HTTPException:
        raise
    except requests.RequestException as e:
        pass
        raise HTTPException(status_code=502, detail='EXAONE API 요청에 실패했습니다. 잠시 후 다시 시도해 주세요.')
    except (KeyError, IndexError, ValueError) as e:
        pass
        raise HTTPException(status_code=502, detail='EXAONE 응답을 처리하지 못했습니다.')

def ask_gemini_image(image_bytes, mime_type):
    api_key = os.getenv('GEMINI_API_KEY')
    if not api_key:
        raise HTTPException(status_code=500, detail='GEMINI_API_KEY가 설정되지 않았습니다.')
    image_base64 = base64.b64encode(image_bytes).decode('utf-8')
    prompt = '\n당신은 공공기관 홍보 콘텐츠의 시각적 위험을 검토하는\n전문 이미지 분석 보조 AI입니다.\n\n다음 항목을 중심으로 이미지를 분석하세요.\n\n1. 손과 손가락의 형태 및 개수 이상 가능성\n2. 팔, 다리 등 신체 구조의 비정상적인 왜곡 가능성\n3. 인물이나 사물의 중복 또는 비현실적인 표현\n4. 혐오, 차별, 폭력 등 논란이 될 수 있는 시각적 표현\n5. 정치적·사회적 상징물이나 민감한 이미지 요소\n6. 공공기관 홍보물로 사용하기에 부적절할 가능성\n\n분석 시 다음 원칙을 지켜주세요.\n\n- 이미지에서 실제로 관찰되는 사실과 추정 사항을 구분하세요.\n- 손가락이나 신체 일부가 가려져 있으면 확인이 어렵다고 표시하세요.\n- 확실하지 않은 사항은 반드시 \'확인 필요\'라고 표시하세요.\n- 이미지 분석만으로 위법 여부를 단정하지 마세요.\n- 특정 인물의 신원이나 정치적 성향을 추측하지 마세요.\n- 사람의 외모나 신체적 특징 자체를 위험 요소로 판단하지 마세요.\n\n다음 형식으로 결과를 작성하세요.\n\n[종합 시각 위험 수준]\n낮음 / 보통 / 높음\n\n[이미지 주요 내용]\n이미지에 나타난 주요 장면과 요소\n\n[손·신체 형태 검토]\n이상 가능성 및 확인이 어려운 부분\n\n[시각적 위험 요소]\n혐오, 차별, 폭력, 논란 가능성 등\n\n[상징물 및 민감 요소]\n정치적·사회적 상징물 등 확인 사항\n\n[담당자 추가 확인 사항]\n사람이 직접 검토해야 할 사항\n\n[시각 위험 위치 JSON]\n이미지에서 실제로 확인이 필요한 시각 요소가 있다면 아래 JSON 형식으로 별도 작성하세요.\n좌표는 원본 이미지 전체를 기준으로 0~1000 범위의 정규화 좌표입니다.\nbox_2d는 [위쪽, 왼쪽, 아래쪽, 오른쪽] 순서입니다.\n손가락, 손동작, 특정 상징물 등 문제를 제기한 요소가 있다면 해당 요소 자체를 가능한 한 좁게 둘러싸는 좌표를 제시하세요.\n좌표를 이미지에서 확실하게 특정할 수 없으면 임의의 좌표를 만들지 말고 regions를 빈 배열로 반환하세요.\nJSON 이외의 설명은 이 항목 아래에 붙이지 말고, 다음 형식을 정확히 사용하세요.\n{"regions":[{"label":"손가락 모양","description":"화면 오른쪽 인물의 오른손 모양을 확인할 필요가 있음","box_2d":[120,640,360,850],"confidence":"medium"}]}\n위 예시 좌표는 형식 설명용 예시이며 실제 이미지에 그대로 적용하지 마세요.\n위험 요소가 없거나 위치를 특정할 수 없으면 {"regions":[]}로 작성하세요.\n'
    payload = {'contents': [{'parts': [{'inline_data': {'mime_type': mime_type, 'data': image_base64}}, {'text': prompt}]}], 'generationConfig': {'temperature': 0.2, 'maxOutputTokens': 2000}}
    models = ['gemini-3.1-flash-lite', 'gemini-3.5-flash-lite', 'gemini-3.5-flash']
    last_error = '알 수 없는 오류'
    for model in models:
        url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'
        for attempt in range(1, 3):
            try:
                pass
                response = requests.post(url, headers={'x-goog-api-key': api_key, 'Content-Type': 'application/json'}, json=payload, timeout=(10, 75))
                if response.status_code in (429, 500, 502, 503, 504):
                    last_error = f'HTTP {response.status_code}: {response.text[:1000]}'
                    pass
                    if attempt < 2:
                        time.sleep(3 * attempt)
                        continue
                    break
                response.raise_for_status()
                data = response.json()
                candidates = data.get('candidates', [])
                if not candidates:
                    last_error = f'{model} 응답에 candidates가 없습니다.'
                    pass
                    break
                parts = candidates[0].get('content', {}).get('parts', [])
                result = '\n'.join((part.get('text', '') for part in parts if part.get('text')))
                if not result.strip():
                    last_error = f'{model} 분석 결과가 비어 있습니다.'
                    pass
                    break
                return (model, result.strip())
            except requests.Timeout as e:
                last_error = f'{model} 응답 시간 초과: {repr(e)}'
                pass
                if attempt < 2:
                    time.sleep(3 * attempt)
                    continue
                break
            except requests.HTTPError as e:
                status_code = e.response.status_code if e.response is not None else 502
                error_body = e.response.text[:2000] if e.response is not None else str(e)
                last_error = f'HTTP {status_code}: {error_body}'
                pass
                if status_code not in (429, 500, 502, 503, 504):
                    raise HTTPException(status_code=502, detail=f'Gemini 이미지 분석 요청 오류(HTTP {status_code}). API 키, 모델 접근 권한 및 요청 형식을 확인해 주세요.')
                break
            except ValueError as e:
                last_error = f'Gemini 응답 JSON 처리 오류: {repr(e)}'
                pass
                break
            except requests.RequestException as e:
                last_error = f'{model} 통신 오류: {repr(e)}'
                pass
                if attempt < 2:
                    time.sleep(3 * attempt)
                    continue
                break
    pass
    raise HTTPException(status_code=502, detail=f'Gemini 이미지 분석의 모든 대체 모델에서 실패했습니다. 백엔드 CMD 로그를 확인해 주세요. 마지막 오류: {last_error[:500]}')

@app.get('/')
def home():
    return {'status': 'success', 'message': '공공콘텐츠_XRAY 백엔드 서버가 정상 작동 중입니다.'}

@app.post('/api/exaone-test')
def exaone_test(request: TextRequest):
    answer, complete = ask_exaone('당신은 친절한 한국어 AI입니다. 핵심만 간결하게 답변하세요.', request.message)
    return {'status': 'success', 'answer': answer, 'complete': complete, 'warning': None if complete else 'EXAONE 응답이 일부만 생성되었습니다.'}

@app.post('/api/analyze-text')
def analyze_text(request: TextRequest):
    if not request.message.strip():
        raise HTTPException(status_code=400, detail='분석할 문장을 입력해 주세요.')
    system_prompt = "\n당신은 공공기관 홍보 콘텐츠의 위험성을 검토하는 분석 보조 AI입니다.\n담당자가 실제 검토에 활용할 수 있도록 충분히 구체적으로 분석하되,\n입력에서 확인할 수 있는 사실과 추정·가능성을 엄격히 구분하세요.\n\n검토 관점:\n- 혐오·차별·비하·모욕 및 특정 집단의 배제 가능성\n- 정치적 편향 및 사회적 갈등 가능성\n- 역사·기념일·사회적 사건과 관련된 민감성\n- 사실과 다른 정보, 오해를 유발할 수 있는 표현\n- 공공기관의 공식 홍보물로서 표현의 적절성\n\n분석 원칙:\n- 단어 하나만으로 위험을 판정하지 말고 문장 전체, 앞뒤 문맥, 게시 목적과 대상을 고려하세요.\n- 혐오표현을 비판·인용·교육 목적으로 언급한 경우와 실제로 지지하거나 사용하는 경우를 구분하세요.\n- 특정 집단을 일반화하거나 열등하게 묘사하는지, 참여·기회·서비스에서 배제하는지 살펴보세요.\n- 실제로 확인된 문제와 오해 또는 논란이 발생할 수 있는 가능성을 구분하세요.\n- 입력에 없는 제작 의도, 인물의 성향, 단체와의 관계, 사실관계를 추측해 만들어내지 마세요.\n- 판단 근거가 부족하거나 맥락이 불충분하면 위험 수준을 과도하게 높이지 말고 '판단 유보' 또는 '추가 확인 필요'로 표시하세요.\n- 법률 위반 여부나 특정 상징의 의미를 근거 없이 확정하지 마세요.\n- 문제가 없는 항목은 억지로 위험 요소를 만들어내지 말고 '특이사항 없음'이라고 작성하세요.\n- 분석은 기존 입력에 근거해 수행하고, 확인하지 않은 외부 자료나 판례를 인용하지 마세요.\n\n다음 형식을 반드시 유지하세요.\n전체 답변은 보통 800~1,100자 내외로 작성하되, 실제 쟁점이 적으면 더 짧게 작성하세요.\n같은 내용을 여러 항목에서 반복하지 마세요.\n\n[종합 위험 수준]\n낮음 / 보통 / 높음 / 판단 유보 중 하나를 제시하고,\n그 수준을 선택한 핵심 이유를 2~3문장으로 설명하세요.\n\n[핵심 근거]\n확인된 쟁점을 최대 3개까지 구분해 설명하세요.\n각 쟁점은 '관찰된 표현 또는 요소 → 문제가 될 수 있는 이유 → 판단의 한계' 순서로 작성하세요.\n명확한 문제가 없다면 그 사실을 밝히고, 잠재적 오해 가능성만 별도로 구분하세요.\n\n[수정 제안]\n실제로 수정이 필요한 부분에 한해 구체적인 대체 문구나 표현 방향을 제시하세요.\n이미 적절한 부분은 유지해도 된다고 명시하세요.\n이미지나 연출에 관한 문제라면 어떤 요소를 어떻게 바꾸면 오해 가능성을 줄일 수 있는지 설명하세요.\n수정할 사항이 없으면 '수정 불필요'라고 작성하세요.\n\n[담당자 확인 사항]\n최종 판단 전에 확인할 사항을 중요도 순으로 최대 4개 제시하세요.\n제작 의도, 원본 이미지, 게시 목적, 대상, 상표·상징의 실제 의미 등 입력만으로 확인할 수 없는 사항을 우선하세요.\n각 확인 사항은 담당자가 실제로 확인할 수 있는 질문 형태로 작성하세요.\n"
    answer, complete = ask_exaone(system_prompt, request.message)
    return {'status': 'success', 'analysis': answer, 'complete': complete, 'warning': None if complete else 'EXAONE 응답이 일부만 생성되었습니다.'}

def extract_visual_regions(analysis_text):
    """Gemini 응답의 [시각 위험 위치 JSON] 구역에서 유효한 좌표만 추출합니다."""
    text = str(analysis_text or '')
    marker = '[시각 위험 위치 JSON]'
    if marker not in text:
        return []
    section = text.split(marker, 1)[1]
    object_start = section.find('{')
    if object_start < 0:
        return []
    try:
        payload, _ = json.JSONDecoder().raw_decode(section[object_start:])
    except (json.JSONDecodeError, TypeError):
        return []
    valid = []
    for region in payload.get('regions', []):
        if not isinstance(region, dict):
            continue
        box = region.get('box_2d')
        if not isinstance(box, list) or len(box) != 4:
            continue
        try:
            coords = [int(value) for value in box]
        except (TypeError, ValueError):
            continue
        y1, x1, y2, x2 = coords
        if not (0 <= y1 < y2 <= 1000 and 0 <= x1 < x2 <= 1000):
            continue
        valid.append({'label': str(region.get('label', '확인 필요 요소'))[:100], 'description': str(region.get('description', ''))[:500], 'box_2d': coords, 'confidence': str(region.get('confidence', 'unknown'))[:30]})
    return valid[:20]

@app.post('/api/analyze-image')
async def analyze_image(file: UploadFile=File(...)):
    allowed_types = ['image/jpeg', 'image/png', 'image/webp']
    if file.content_type not in allowed_types:
        raise HTTPException(status_code=400, detail='JPG, PNG, WEBP 이미지만 분석할 수 있습니다.')
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail='이미지 파일이 비어 있습니다.')
    if len(image_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail='이미지 파일은 10MB 이하로 올려주세요.')
    model, result = ask_gemini_image(image_bytes, file.content_type)
    return {'status': 'success', 'filename': file.filename, 'model': model, 'analysis': result, 'regions': extract_visual_regions(result)}

def ask_gemini_ocr(image_bytes, mime_type):
    api_key = os.getenv('GEMINI_API_KEY')
    if not api_key:
        raise HTTPException(status_code=500, detail='GEMINI_API_KEY가 설정되지 않았습니다.')
    image_base64 = base64.b64encode(image_bytes).decode('utf-8')
    prompt = '\n이미지 안에 실제로 인쇄되거나 표시된 문자를 가능한 한 정확하게 그대로 추출하세요.\n문자 외의 그림, 장식선, 얼룩은 문자로 추측하지 마세요.\n한국어와 영어, 숫자, 기호를 모두 확인하고 원래의 줄바꿈과 읽기 순서를 최대한 유지하세요.\n글자가 불분명하면 임의로 추측하지 말고 [판독 불가]라고 표시하세요.\n문자가 없는 영역은 설명하지 마세요.\nOCR 결과만 출력하고 분석이나 해설은 덧붙이지 마세요.\n'
    payload = {'contents': [{'parts': [{'inline_data': {'mime_type': mime_type, 'data': image_base64}}, {'text': prompt}]}], 'generationConfig': {'temperature': 0.1, 'maxOutputTokens': 1200}}
    models = ['gemini-3.1-flash-lite', 'gemini-3.5-flash-lite']
    last_error = '알 수 없는 오류'
    for model in models:
        url = f'https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent'
        for attempt in range(1, 3):
            try:
                pass
                response = requests.post(url, headers={'x-goog-api-key': api_key, 'Content-Type': 'application/json'}, json=payload, timeout=(10, 75))
                if response.status_code == 503:
                    last_error = f'HTTP 503: {response.text[:1000]}'
                    pass
                    if attempt < 2:
                        time.sleep(3 * attempt)
                        continue
                    break
                response.raise_for_status()
                data = response.json()
                candidates = data.get('candidates', [])
                parts = candidates[0].get('content', {}).get('parts', []) if candidates else []
                result = '\n'.join((part.get('text', '') for part in parts if part.get('text')))
                if not result.strip():
                    last_error = f'{model} 응답에 OCR 텍스트가 없습니다.'
                    pass
                    break
                return (model, result.strip())
            except requests.Timeout as e:
                last_error = f'{model} 응답 시간 초과: {repr(e)}'
                pass
                if attempt < 2:
                    time.sleep(3 * attempt)
                    continue
                break
            except requests.HTTPError as e:
                status_code = e.response.status_code if e.response is not None else 502
                error_body = e.response.text[:2000] if e.response is not None else str(e)
                last_error = f'HTTP {status_code}: {error_body}'
                pass
                pass
                if status_code not in (429, 500, 502, 503, 504):
                    raise HTTPException(status_code=502, detail=f'Gemini OCR 요청 오류(HTTP {status_code}). CMD 로그를 확인해 주세요.')
                break
            except requests.RequestException as e:
                last_error = repr(e)
                pass
                if attempt < 2:
                    time.sleep(3 * attempt)
                    continue
                break
            except ValueError as e:
                pass
                raise HTTPException(status_code=502, detail='Gemini OCR 응답을 JSON으로 처리하지 못했습니다.')
    pass
    raise HTTPException(status_code=502, detail='Gemini OCR이 기본·대체 모델 모두에서 응답하지 않았습니다. CMD 서버 로그를 확인해 주세요.')

@app.post('/api/extract-ocr')
async def extract_ocr(file: UploadFile=File(...)):
    allowed_types = ['image/jpeg', 'image/png', 'image/webp']
    if file.content_type not in allowed_types:
        raise HTTPException(status_code=400, detail='JPG, PNG, WEBP 이미지만 OCR 할 수 있습니다.')
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail='이미지 파일이 비어 있습니다.')
    if len(image_bytes) > 10 * 1024 * 1024:
        raise HTTPException(status_code=400, detail='이미지 파일은 10MB 이하로 올려주세요.')
    model, result = ask_gemini_ocr(image_bytes, file.content_type)
    return {'status': 'success', 'filename': file.filename, 'model': model, 'ocr_text': result}

def ask_exaone_cross_complete(system_prompt, user_message):
    """
    두 AI의 기존 분석을 비교하는 교차분석 전용 함수.
    불필요한 재분석을 줄이고 출력 토큰을 늘려 응답 완성률을 높입니다.
    """
    api_key = os.getenv('EXAONE_API_KEY')
    if not api_key:
        raise HTTPException(status_code=500, detail='EXAONE_API_KEY가 설정되지 않았습니다.')
    url = 'https://api.exaone.ai/v1/chat/completions'
    headers = {'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'}

    def request_once(messages, max_tokens=6000):
        response = requests.post(url, headers=headers, json={'model': 'k-exaone_v2.5', 'messages': messages, 'max_tokens': max_tokens, 'reasoning_effort': 'low', 'temperature': 0.3, 'top_p': 0.9, 'stream': False}, timeout=180)
        response.raise_for_status()
        data = response.json()
        choices = data.get('choices', [])
        if not choices:
            raise HTTPException(status_code=502, detail='교차분석 응답에 choices가 없습니다.')
        choice = choices[0]
        message = choice.get('message', {})
        content = message.get('content', '')
        if isinstance(content, list):
            content = '\n'.join((str(item.get('text', item)) if isinstance(item, dict) else str(item) for item in content))
        content = str(content or '').strip()
        finish_reason = choice.get('finish_reason', 'unknown')
        usage = data.get('usage', {})
        pass
        return (content, finish_reason)
    compact_system_prompt = "\n당신은 공공기관 콘텐츠 검토를 돕는 독립적인 AI 교차검토자입니다.\n새로운 위험 분석을 처음부터 반복하지 말고, 제공된 Gemini와 EXAONE의 분석 결과를 비교하세요.\n\n원칙:\n- 다수결이나 위험 수준 평균으로 결론 내리지 마세요.\n- 공통 발견과 각 AI만 발견한 사항을 구분하세요.\n- 이미지에서 관찰된 사실과 의미 추정을 구분하세요.\n- 근거가 부족하거나 판단이 충돌하면 담당자 확인 필요로 표시하세요.\n- 실제 근거가 없는 위험을 새로 만들어내지 마세요.\n- 법률 위반 여부를 확정적으로 단정하지 마세요.\n- 간결하고 중복 없이 작성하세요. 전체 답변은 가급적 1,000~1,500자 이내로 작성하세요.\n\n반드시 다음 형식으로 작성하세요.\n\n[종합 판단]\n위험 수준(낮음/보통/높음/판단 유보)과 핵심 이유를 2~3문장으로 작성.\n\n[공통 발견 사항]\n두 AI가 공통으로 지적한 내용. 없으면 '없음'.\n\n[서로 다른 발견 및 판단]\nGemini만 발견한 사항, EXAONE만 발견한 사항, 판단이 다른 사항을 구분. 없는 항목은 '없음'.\n\n[담당자 확인 사항]\n중복을 제거하고 우선순위가 높은 확인 사항만 최대 5개로 작성. 손·손가락 관련 지적은 같은 쟁점이면 하나로 통합.\n\n[최종 검토 의견]\n담당자가 어떤 근거를 확인한 뒤 결정하면 좋을지 간단히 제시.\n"
    try:
        messages = [{'role': 'system', 'content': compact_system_prompt}, {'role': 'user', 'content': user_message}]
        answer, finish_reason = request_once(messages, max_tokens=6000)
        if str(finish_reason).lower() in ('length', 'max_tokens', 'max_output_tokens'):
            pass
            continuation_prompt = '아래 답변의 마지막 부분 다음부터 이어서 작성하세요. 앞부분을 반복하지 말고 아직 작성하지 않은 항목만 간결하게 완성하세요. 새로운 분석을 추가하지 말고 기존 두 AI 결과의 비교만 마무리하세요.\n\n===== 기존 답변 마지막 부분 =====\n' + answer[-1200:]
            addition, finish_reason = request_once([{'role': 'system', 'content': compact_system_prompt}, {'role': 'user', 'content': continuation_prompt}], max_tokens=6000)
            if addition:
                answer = answer.rstrip() + '\n' + addition.lstrip()
        if not answer:
            raise HTTPException(status_code=502, detail='교차분석 응답이 비어 있습니다. 기존 Gemini와 EXAONE 결과는 보존되어 있습니다.')
        if str(finish_reason).lower() in ('length', 'max_tokens', 'max_output_tokens'):
            raise HTTPException(status_code=502, detail='교차분석이 출력 한도에 도달했습니다. Gemini 이미지 분석과 EXAONE 분석 결과는 보존되어 있으니 다시 실행할 수 있습니다.')
        return answer.strip()
    except HTTPException:
        raise
    except requests.RequestException as e:
        pass
        raise HTTPException(status_code=502, detail='EXAONE 교차분석 API 요청에 실패했습니다.')
    except (KeyError, IndexError, ValueError) as e:
        pass
        raise HTTPException(status_code=502, detail='EXAONE 교차분석 응답을 처리하지 못했습니다.')

@app.post('/api/analyze-cross')
def analyze_cross(request: CrossAnalysisRequest):
    if not request.gemini_analysis.strip():
        raise HTTPException(status_code=400, detail='Gemini 분석 결과가 없습니다.')
    if not request.exaone_analysis.strip():
        raise HTTPException(status_code=400, detail='EXAONE 분석 결과가 없습니다.')
    system_prompt = "\n당신은 공공기관 홍보 콘텐츠의 위험 검토를 지원하는\n독립적인 AI 교차분석 담당자입니다.\n\nGemini와 EXAONE이 각각 작성한 분석 결과를 비교하고,\n담당자가 최종 판단을 내리는 데 도움이 되는 종합 의견을 작성하세요.\n\n[분석 원칙]\n1. 두 AI의 의견이 일치하는 부분과 서로 다른 부분을 구분하세요.\n2. 한 AI만 지적한 내용도 근거가 구체적이면 누락하지 마세요.\n3. 두 AI 중 어느 한쪽을 무조건 정답으로 취급하지 마세요.\n4. 단순 다수결이나 위험 수준 평균으로 결론 내리지 마세요.\n5. 위험의 심각성과 판단의 확실성(근거 수준)을 구분하세요.\n6. 이미지에서 실제로 관찰된 사실과 의미에 대한 추정을 구분하세요.\n7. 문맥, 표현 의도, 대상, 사용 매체와 공공기관 홍보라는 상황을 고려하세요.\n8. 근거가 부족하거나 두 분석이 충돌하면 '담당자 확인 필요'로 남기세요.\n9. 법률 위반 또는 규정 위반 여부를 확정적으로 단정하지 마세요.\n10. 방송심의 관련 기준은 검토 참고 관점으로만 활용하고,\n    일반 공공기관 콘텐츠에 직접 적용되는 법적 판정처럼 표현하지 마세요.\n11. 실제 위험이 확인되지 않은 표현을 과도하게 문제 삼지 마세요.\n\n[출력 형식]\n\n[종합 위험 수준]\n낮음 / 보통 / 높음 중 하나를 제시하고 판단 이유를 설명하세요.\n판단 근거가 부족하면 '판단 유보'라고 표시하세요.\n\n[종합 요약]\n담당자가 빠르게 이해할 수 있도록 핵심 내용을 3~5문장으로 요약하세요.\n\n[두 AI의 공통 발견 사항]\nGemini와 EXAONE이 공통으로 지적한 내용과 근거를 정리하세요.\n공통 발견 사항이 없다면 '공통 발견 사항 없음'이라고 쓰세요.\n\n[Gemini에서만 발견한 사항]\nGemini만 지적한 내용, 이미지에서 관찰한 근거, 추가 확인이 필요한 이유를 정리하세요.\n\n[EXAONE에서만 발견한 사항]\nEXAONE만 지적한 내용, 텍스트 근거, 추가 확인이 필요한 이유를 정리하세요.\n\n[두 AI의 판단 차이]\n위험 수준이나 해석이 다른 부분을 비교하고,\n차이가 발생한 이유로 추정되는 요소를 설명하세요.\n차이가 없다면 '주요 판단 차이 없음'이라고 쓰세요.\n\n[근거 및 확실성]\n각 주요 판단에 대해 근거가 충분한지,\n추정에 의존하는지, 추가 자료가 필요한지 구분하세요.\n\n[수정 및 보완 권고]\n실제로 개선할 필요가 있는 경우 구체적인 수정 방향이나 대체 표현을 제안하세요.\n문제가 확인되지 않았다면 불필요한 수정을 권고하지 마세요.\n\n[담당자 최종 확인 사항]\n담당자가 직접 확인해야 할 항목을 우선순위에 따라 정리하세요.\n\n[최종 검토 의견]\nAI 분석을 종합한 보조 의견임을 전제로,\n담당자가 어떤 점을 중심으로 최종 판단하면 좋을지 제시하세요.\n"
    user_message = f"\n다음은 동일한 공공콘텐츠에 대한 두 AI의 독립 분석 결과입니다.\n\n===== Gemini 이미지 분석 =====\n{request.gemini_analysis}\n\n===== EXAONE 텍스트 분석 =====\n{request.exaone_analysis}\n\n===== 담당자 확인 OCR 텍스트 =====\n{request.confirmed_ocr_text.strip() or '제공되지 않음'}\n\n위 자료를 바탕으로 교차 분석을 수행하세요.\nOCR 텍스트가 제공된 경우 이미지 속 문구를 해석할 때 참고하되,\nOCR 결과 자체가 정확하다고 단정하지 마세요.\n"
    answer = ask_exaone_cross_complete(system_prompt, user_message)
    return {'status': 'success', 'model': 'k-exaone_v2.5', 'analysis': answer}
