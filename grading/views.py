import base64
import io
import json
import os
import tempfile
import uuid

from django.conf import settings
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_protect
from django.views.decorators.http import require_POST

from PIL import Image

from .forms import FundusImageUploadForm
from .services import inference
from .services.advisor import get_advisor_answer
from .services.inference import ImageQualityError, run_inference
from .services.render import render_answer_html


def _make_upload_preview_base64(path, max_side=512):
    """Small in-memory JPEG of the uploaded image for display only; nothing is saved."""
    try:
        with Image.open(path) as img:
            img = img.convert('RGB')
            img.thumbnail((max_side, max_side))
            buf = io.BytesIO()
            img.save(buf, format='JPEG', quality=85)
        return base64.b64encode(buf.getvalue()).decode('ascii')
    except Exception:
        return None


def _model_info(threshold):
    """'ResNet-50 - 30 passes - review threshold 0.479', built from the loaded objects; parts that can't be read are left out."""
    parts = []
    try:
        model = inference._state.get('model')
        if type(model).__name__ == 'ResNet':
            # Bottleneck ResNets: depth = 2 + 3 * (number of blocks in layer1-4)
            blocks = sum(len(getattr(model, f'layer{i}')) for i in range(1, 5))
            parts.append(f'ResNet-{2 + 3 * blocks}')
    except Exception:
        pass
    passes = getattr(inference, 'NUM_PASSES', None)
    if passes:
        parts.append(f'{passes} passes')
    if threshold is not None:
        parts.append(f'review threshold {threshold:.3f}')
    return ' - '.join(parts)


def index(request):
    form = FundusImageUploadForm()
    result = None
    error = None

    if request.method == 'POST':
        request.session.pop('advisor_context', None)
        request.session.pop('chat_session_id', None)
        form = FundusImageUploadForm(request.POST, request.FILES)
        if form.is_valid():
            image = form.cleaned_data['image']
            suffix = '.' + image.name.rsplit('.', 1)[-1].lower()
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            try:
                for chunk in image.chunks():
                    tmp.write(chunk)
                tmp.close()
                result = run_inference(tmp.name)
                result['uploaded_base64'] = _make_upload_preview_base64(tmp.name)
            except ImageQualityError as exc:
                error = str(exc)
            except Exception as exc:
                error = f'Could not analyze this image: {exc}'
            finally:
                os.remove(tmp.name)

            if result is not None:
                result['confidence_pct'] = f"{result['confidence']:.1%}"
                # class_probs is in grade order 0-4; label as "N - Name", highest first
                probs = [
                    {'label': f'{i} - {name}', 'value': prob,
                     'text': f'{prob:.1%}', 'width': f'{prob * 100:.1f}',
                     'grade': i, 'predicted': i == result['grade']}
                    for i, (name, prob) in enumerate(result['class_probs'].items())
                ]
                result['probs_sorted'] = sorted(probs, key=lambda p: p['value'], reverse=True)
                # Display-only values for the metric bars (CSS widths as plain decimals).
                result['confidence_width'] = f"{result['confidence'] * 100:.1f}"
                result['uncertainty_width'] = f"{min(max(result['uncertainty'], 0), 1) * 100:.1f}"
                threshold = inference._state.get('threshold')
                result['threshold'] = threshold
                result['threshold_width'] = (
                    f"{min(max(threshold, 0), 1) * 100:.1f}" if threshold is not None else None
                )
                result['uploaded_name'] = image.name
                result['model_info'] = _model_info(threshold)
                request.session['advisor_context'] = {
                    'grade': result['grade'],
                    'grade_name': result['grade_name'],
                    'confidence': result['confidence_pct'],
                    'uncertainty_status': result['uncertainty_status'],
                }
                request.session['chat_session_id'] = uuid.uuid4().hex

    return render(request, 'grading/index.html', {
        'form': form,
        'result': result,
        'error': error,
        'max_upload_mb': f'{settings.MAX_UPLOAD_SIZE_BYTES / (1024 * 1024):.0f}',
    })


@require_POST
@csrf_protect
def chat(request):
    def reply(answer, status=200):
        # Every response carries the raw text and a sanitized HTML rendering of it.
        return JsonResponse({'answer': answer, 'html': render_answer_html(answer)}, status=status)

    try:
        payload = json.loads(request.body or b'{}')
    except ValueError:
        return reply('Invalid request.', 400)

    message = payload.get('message') if isinstance(payload, dict) else None
    if not isinstance(message, str) or not message.strip():
        return reply('Please enter a message.', 400)

    context = request.session.get('advisor_context')
    chat_session_id = request.session.get('chat_session_id')
    if not context or not chat_session_id:
        return reply('Analyze an image first.')

    try:
        answer = get_advisor_answer(message.strip(), context, chat_session_id)
    except NotImplementedError:
        return reply('The advisor is not available yet.', 501)
    except Exception as exc:
        return reply(f'The advisor failed: {exc}', 500)

    return reply(answer)
