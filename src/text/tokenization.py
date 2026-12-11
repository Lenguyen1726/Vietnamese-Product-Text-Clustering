# Tách từ tiếng Việt: pyvi ghép từ ghép (tai_nghe), NLTK tách token
import re

try:
    from nltk.tokenize import RegexpTokenizer
    tokenizer = RegexpTokenizer(r"\w+(?:[.\-]\w+)*")
    split_tokens = tokenizer.tokenize
except ImportError:
    print("CẢNH BÁO: chưa cài nltk, tạm dùng re. Hãy: pip install nltk")
    split_tokens = lambda text: re.findall(r"\w+(?:[.\-]\w+)*", text)

try:
    from pyvi import ViTokenizer
except ImportError:
    ViTokenizer = None
    print("CẢNH BÁO: chưa cài pyvi nên KHÔNG tách được từ ghép. Hãy: pip install pyvi")

STOPWORDS = set("""và là của có cho các những một được với trong này đó khi để từ đến ra vào
thì mà ở như cũng rất sẽ đã đang bị bởi về theo trên dưới hoặc hay nên còn lại nhiều hơn
bạn chúng_tôi shop sản_phẩm giúp sử_dụng dễ_dàng mang""".split())


def word_segment(text):
    return ViTokenizer.tokenize(text) if ViTokenizer else text


def tokenize(text):
    tokens = split_tokens(word_segment(text))
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1 and not t.replace(".", "").isdigit()]
