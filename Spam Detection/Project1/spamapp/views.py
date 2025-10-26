from pathlib import Path
import logging
import sys
import re
from django.shortcuts import render
from django.conf import settings

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# Add a console handler to see debug output
handler = logging.StreamHandler(sys.stdout)
handler.setLevel(logging.DEBUG)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
handler.setFormatter(formatter)
logger.addHandler(handler)

try:
    # Prefer joblib for scikit-learn objects; fall back to pickle if necessary
    import joblib as _joblib
    logger.info('joblib imported successfully')
except Exception:
    logger.warning('joblib import failed, will use pickle')
    _joblib = None


# Attempt to load model and vectorizer once at import time.
TFIDF_FILENAME = 'tfidf_vectorizer.pkl'
CLF_FILENAME = 'classifier.pkl'
CONFIG_FILENAME = 'config.json'

tfidf = None
clf = None

def _try_load(path: Path):
    if not path.exists():
        logger.debug('Path does not exist: %s', path)
        return None
    try:
        if _joblib:
            logger.debug('Loading with joblib: %s', path)
            return _joblib.load(str(path))
        else:
            # fallback to pickle
            import pickle as _pickle
            logger.debug('Loading with pickle: %s', path)
            with open(path, 'rb') as f:
                obj = _pickle.load(f)
                logger.debug('Successfully loaded %s: %s', path, type(obj).__name__)
                return obj
    except Exception as e:
        logger.exception('Failed to load %s: %s', path, e)
        return None


_CANDIDATE_DIRS = []
APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
_CANDIDATE_DIRS.append(APP_DIR / 'saved_model')
_CANDIDATE_DIRS.append(PROJECT_ROOT / 'saved_model')
_CANDIDATE_DIRS.append(APP_DIR)
_CANDIDATE_DIRS.append(PROJECT_ROOT)

for d in _CANDIDATE_DIRS:
    if tfidf is None:
        tfidf = _try_load(d / TFIDF_FILENAME)
    if clf is None:
        clf = _try_load(d / CLF_FILENAME)
    if tfidf is not None and clf is not None:
        logger.info('Loaded model and vectorizer from %s', d)
        break

# Load optional config (threshold)
import json
threshold = 0.5
config_path = None
for d in _CANDIDATE_DIRS:
    p = d / CONFIG_FILENAME
    if p.exists():
        try:
            cfg = json.loads(p.read_text())
            threshold = float(cfg.get('threshold', threshold))
            config_path = p
            logger.info('Loaded config from %s: threshold=%s', p, threshold)
            break
        except Exception:
            logger.exception('Failed to read config file %s', p)


def home(request):
    """Render the home page (GET).

    If you want to show a prediction result after POST, the same template
    will receive context containing `prediction` and `text` keys.
    """
    return render(request, 'spamapp/home.html')


def predict(request):
    """Handle POST: read form text, vectorize, predict, and render template.

    Returns the `home.html` template with context:
      - 'prediction': the model output (string)
      - 'text': the original input text
      - 'error': optional error message
    """
    if request.method != 'POST':
        # For non-POST, just render the home page
        return render(request, 'spamapp/home.html')

    # Read text from POST (form field 'text' preferred)
    text = request.POST.get('text')
    if not text:
        try:
            body = request.body
            if body:
                text = body.decode('utf-8')
        except Exception:
            text = None

    context = {'text': text}

    if not text or not text.strip():
        context['error'] = 'No text provided for prediction.'
        return render(request, 'spamapp/home.html', context)

    if tfidf is None or clf is None:
        context['error'] = (
            'Model or vectorizer not found. Place the files '
            f"'{TFIDF_FILENAME}' and '{CLF_FILENAME}' in a 'saved_model' folder "
            'or in the app/project root.'
        )
        return render(request, 'spamapp/home.html', context)

    try:
        # Clean the text same as training (match notebook clean_text)
        def clean_text(s):
            if s is None:
                return ""
            s = str(s).lower()
            s = re.sub(r'http\S+', '', s)           # remove urls
            s = re.sub(r'\@\w+', '', s)             # remove mentions
            s = re.sub(r'[^a-z0-9\s]', ' ', s)      # keep alphanum
            s = re.sub(r'\s+', ' ', s).strip()
            # remove stopwords using a built-in list to avoid nltk dependency at runtime
            STOPWORDS = {
                'i','me','my','myself','we','our','ours','ourselves','you','your','yours',
                'yourself','yourselves','he','him','his','himself','she','her','hers','herself',
                'it','its','itself','they','them','their','theirs','themselves','what','which',
                'who','whom','this','that','these','those','am','is','are','was','were','be','been',
                'being','have','has','had','having','do','does','did','doing','a','an','the','and',
                'but','if','or','because','as','until','while','of','at','by','for','with','about',
                'against','between','into','through','during','before','after','above','below','to',
                'from','up','down','in','out','on','off','over','under','again','further','then','once',
                'here','there','when','where','why','how','all','any','both','each','few','more','most',
                'other','some','such','no','nor','not','only','own','same','so','than','too','very',
                's','t','can','will','just','don','should','now'
            }
            words = [w for w in s.split() if w not in STOPWORDS]
            return " ".join(words)

        text_clean = clean_text(text)

        logger.info('Attempting prediction for text: %s...', text_clean[:100])
        # Use transform (not fit_transform)
        X = tfidf.transform([text_clean])
        logger.debug('Vectorized features shape: %s', X.shape)
        try:
            logger.debug('Vectorized features: %s', X.toarray())
        except Exception:
            logger.debug('Vectorized features (toarray) failed; likely sparse large vector')

        # Prefer probability-based decision so threshold can be tuned
        if hasattr(clf, 'predict_proba'):
            prob = float(clf.predict_proba(X)[:, 1][0])
            logger.info('Predicted spam probability: %s', prob)
            prediction = 'spam' if prob >= 0.46 else 'ham'
            context['probability'] = prob
        else:
            pred = clf.predict(X)
            logger.info('Raw model prediction: %s (type: %s)', pred[0], type(pred[0]))
            pred_value = pred[0]
            if isinstance(pred_value, (int, bool)):
                prediction = 'spam' if pred_value == 1 else 'ham'
            else:
                pred_str = str(pred_value).lower()
                prediction = 'spam' if pred_str in ['spam', 'true', '1'] else 'ham'

        logger.info('Final mapped prediction: %s', prediction)
        context['prediction'] = prediction

    except Exception as e:
        logger.exception('Prediction failed: %s', e)
        context['error'] = 'Prediction failed: see server logs.'

    return render(request, 'spamapp/home.html', context)
