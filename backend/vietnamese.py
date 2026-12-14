"""Conservative phrase-based accent restoration for Vietnamese game reviews."""

import re
import unicodedata


def _fold(word: str) -> str:
    decomposed = unicodedata.normalize("NFD", word.casefold().replace("đ", "d"))
    return "".join(c for c in decomposed if not unicodedata.combining(c))


# Prefer context over guessing ambiguous syllables (ban, do, may, dung, cho...).
# Keep accented phrases as the single source for the unaccented lookup keys.
_PHRASES = """
trò chơi|tựa game|game này|game hay|game dở|game tệ|con game|bản game|chơi game
đồ họa|hình ảnh|màu sắc|âm thanh|sống động|nhạc nền|lồng tiếng|ánh sáng|hiệu ứng|âm nhạc
cốt truyện|nội dung|nhân vật|nhà phát triển|nhà phát hành|người chơi|bạn bè|hội bạn
điều khiển|lối chơi|cách chơi|nhiệm vụ|chiến đấu|hệ thống|vật phẩm|bản đồ|trận đấu
đối thủ|võ đài|bắn súng|thế giới|thế giới mở|phiêu lưu|kinh dị|nhập vai|giải đố
máy chủ|máy tính|điện thoại|màn hình|bàn phím|tay cầm|cấu hình|tốc độ|khung hình
chạy mượt|hoạt động|chạy chậm|máy yếu|kết nối|mất mạng|mất kết nối|giật lag
tải về|tải lại|tải game|cài đặt|cài lại|đăng nhập|tài khoản|bản vá|cập nhật
mở được|chơi được|vào được|vào trận|khởi động|sửa lỗi|bị lỗi|bị treo|bị văng
liên tục|thường xuyên|đôi khi|nhiều lúc|mỗi lần|lần đầu|lần sau|hai lần|nhiều lần
bỏ cuộc|muốn bỏ|chờ mãi|chơi mãi|chơi lại|chơi thử|chơi cùng|chơi vui|chơi lâu|khó chơi
chơi một mình|một mình|một lúc|một chút|một số|một mạch|tới sáng|đến giờ
thời gian|quá lâu|quá chậm|quá nhạt|quá tệ|quá khó|quá dễ|quá đắt|quá nhiều
rất hay|rất vui|rất tệ|rất tốt|rất đẹp|rất thích|rất chán|rất đáng|rất mượt
thích nhất|hay nhất|tệ nhất|đẹp nhất|tốt nhất|đồ họa đẹp|lặp lại|lặp đi lặp lại
giới thiệu|khuyên mua|nên mua|đừng mua|đừng tải|đừng chơi|đừng phí|dùng thử|sử dụng
phí tiền|tiền mua|giá tiền|đáng tiền|đáng mua|đáng chơi|đáng giá|đáng từng xu
miễn phí|hoàn tiền|bỏ tiền|nạp tiền|không nạp|hối hận|giảm giá|phải trả|mua lại
tôi thấy|tôi nghĩ|tôi đã|tôi sẽ|tôi rất|tôi không|mình đã|mình sẽ|mình mê
vì nó|vì sao|tuy nhiên|mặc dù|thật sự|thực sự|cảm thấy|thất vọng|hài lòng
khó chịu|nhàm chán|thú vị|tuyệt vời|xuất sắc|hấp dẫn|thú thật|không chán
không thể|không có|không được|không thích|không nên|không đáng|không hề|không phải
vui lắm|hay lắm|tệ lắm|chán quá|hay quá|quá hay|rất cuốn|cực kỳ|cải thiện
trải nghiệm|chất lượng|tối ưu|tối ưu hóa|hiệu năng|vấn đề|phiên bản|kết thúc
đã tay|ngon bổ rẻ|đỉnh của chóp|xịn sò|bá cháy|chốt đơn|hút máu|như hạch
bom xịt|phá đảo|văng game|gỡ game|cuốn vãi|game rác|muốn xỉu|mê ly|mỗi tội
phát ngán|chán ngắt|cày cuốc|cày chay|đáng đồng tiền|chơi lại được|đáng đồng tiền bát gạo
bản cập nhật|bản mới|bản cũ|bản dịch|bản vá lỗi|làm game|làm nhiệm vụ|làm lại|làm sao
bạn tôi|bạn mình|bạn chơi|với bạn|bạn nên|bạn không|cho bạn bè|với bạn bè|không ai|ai cũng|chơi đi
game chán|game ổn|game quá|game vui|game cuốn|game lỗi|game đỉnh|game mượt|game xịn
game là|đây là|thật là|đúng là|tí nào|ko hay|ko thích|ko đáng|ko chơi|ko được|ko có
vẫn còn|bao giờ|bây giờ|mấy giờ|số giờ|mấy lần|mấy ngày|nhiều giờ|đồng hồ|tiếng việt
chơi trên|mượt trên|trên máy|mượt mà|tạo hình|chuyển động|đánh nhau|đánh giá|những người
mở khóa|nâng cấp|nhập môn|mới chơi|nội tại|vào được trận|nạp thẻ|quảng cáo|chơi trực tuyến
giá cao|giá rẻ|rất ổn|quá ổn|dùng nhiều|dùng rất|dùng để|trợ giúp|chậm quá|mới nhất
thỉnh thoảng|thất bại|đơn giản|phức tạp|đau đầu|công bằng|thời lượng|cuốn hút|mãn nhãn
thư giãn|giao diện|thao tác|mất thời gian|bị mất|dữ liệu|lưu game|tải xuống|treo máy
cái này|cái gì|cái kết|không ổn|máy mình|nóng máy|mấy tiếng|không vào|dễ chơi
giá như|nên thử|đừng nên|game ko|game khum|game đơ|phần thưởng|ít lỗi|ít người
thiết kế|tốn tiền|thật đáng|cày mãi|lãng phí|ổn áp|tạm ổn|mất tiền|nhanh chán
"""

# Only use these defaults after detecting Vietnamese. Avoid English words like
# "me", "do", "game", "ban", "may", "no", "to", "am" as isolated substitutions.
_DEFAULTS = """
tôi mình chơi rất thích không chưa chẳng nhưng mà vì quá đẹp tệ chán này thật
được đã sẽ vẫn rồi nhiều muốn mãi thấy còn lúc với cũng cần thêm lại và các
yêu ghét tốt kém mượt giật chuột tiền nạp rẻ đắt khá lắm luôn tuyệt cuốn xấu
thì một lần mới nào nên đang phải nhất màn vậy lỗi bị cực dễ khó
chạy đỉnh hơn vừa giúp sửa hoàn đáng đến nhạc là trận trên giờ chậm hơi
từng hoài thất suốt hẳn cùng cứ nâng cấp
"""

_SLANG = {
    "cuốn vãi": "vô cùng hấp dẫn", "cuốn vl": "rất hấp dẫn", "cuốn vcl": "rất hấp dẫn",
    "cuốn phết": "khá hấp dẫn", "cuốn hút": "hấp dẫn", "cuốn": "hấp dẫn",
    "đỉnh của chóp": "tuyệt vời", "game đỉnh": "trò chơi tuyệt vời",
    "đỉnh cao": "xuất sắc", "xịn sò": "rất hay", "xịn": "chất lượng cao",
    "ngon bổ rẻ": "vừa tốt vừa rẻ", "con game": "trò chơi", "bá cháy": "rất tuyệt",
    "chơi một mạch": "chơi liên tục", "nghe là mê": "nghe là thích",
    "ổn áp": "khá tốt", "ngốn ram": "dùng quá nhiều bộ nhớ RAM",
    "vui bá cháy": "rất vui", "mê ly": "tuyệt vời", "mỗi tội": "nhưng",
    "chốt đơn": "mua game", "hội bạn": "bạn bè", "phá đảo": "hoàn thành trò chơi",
    "đã tay": "rất thú vị", "đã tay cực": "vô cùng thú vị",
    "combat": "chiến đấu", "map": "bản đồ", "server": "máy chủ",
    "như hạch": "rất tệ", "bom xịt": "một sự thất vọng", "phát ngán": "rất nhàm chán",
    "game rác": "trò chơi tồi tệ", "bug": "lỗi", "gỡ game": "gỡ cài đặt trò chơi",
    "toàn bug": "rất nhiều lỗi", "gỡ luôn": "gỡ cài đặt ngay", "cho nhẹ máy": "để giải phóng bộ nhớ",
    "hút máu": "ép người chơi trả tiền", "hút máu quá": "ép người chơi trả quá nhiều tiền",
    "p2w": "phải trả tiền để thắng",
    "không nạp": "không trả tiền", "khỏi chơi": "không thể chơi",
    "văng game": "trò chơi bị thoát đột ngột", "crash game": "trò chơi bị lỗi và thoát",
    "lag muốn xỉu": "chạy rất chậm vì lag", "giật lag": "chạy chậm vì lag",
    "bị giật lag": "chạy chậm vì lag", "ko": "không", "khum": "không",
    "khoong": "không", "k0": "không", "đc": "được", "mik": "mình", "ko dc": "không được",
}

_WORD = re.compile(r"\w+")
_MARK = re.compile(r"[ăđơưạ-ỹ]")
_ACCENTS = {_fold(word): word for word in _DEFAULTS.split()}
_ACCENTS.update({_fold(p): p for line in _PHRASES.strip().splitlines() for p in line.split("|")})
_ACCENTS.update({_fold(p): p for p in _SLANG if not p.isascii()})
_ACCENTED_WORDS = set(_ACCENTS.values()) | {"tuy", "có", "rác", "vãi", "nhàm", "hài"}
_MAX_WORDS = max(len(p.split()) for p in _ACCENTS)
_SIGNALS = {"toi", "minh", "choi", "khong", "thich", "qua", "nhung", "dep",
            "te", "lam", "duoc", "cham", "chan", "loi", "khum", "rat", "vui", "nay"}


def _match(words, keys, i):
    """Longest compatible phrase, without overriding accents the author supplied."""
    for size in range(min(len(words) - i, _MAX_WORDS), 0, -1):
        candidate = _ACCENTS.get(" ".join(keys[i:i + size]))
        if candidate and all(w.isascii() or w == target
                             for w, target in zip(words[i:i + size], candidate.split())):
            return candidate
    return None


def is_vietnamese(text: str) -> bool:
    folded = unicodedata.normalize("NFC", text.casefold())
    if _MARK.search(folded) or folded.strip(" .!?") in {"hay", "vui", "chán", "tệ", "cuon", "chan qua"}:
        return True
    words = _WORD.findall(folded)
    if len(_SIGNALS.intersection(words)) >= 2:
        return True
    keys = [_fold(word) for word in words]
    for i, word in enumerate(words):
        if not word.isascii() and word in _ACCENTED_WORDS:
            return True
        phrase = _match(words, keys, i)
        if phrase and " " in phrase:
            return True
    return False


def _restore_span(match: re.Match) -> str:
    original = match.group().split()
    words = [word.casefold() for word in original]
    keys = [_fold(word) for word in words]
    restored = []
    i = 0
    while i < len(words):
        phrase = _match(words, keys, i)
        if not phrase:
            restored.append(original[i])
            i += 1
            continue
        for target in phrase.split():
            raw = original[i]
            if raw.casefold() == target:
                restored.append(raw)
            else:
                restored.append(target.capitalize() if raw[0].isupper() else target)
            i += 1
    return " ".join(restored)


_SPAN = re.compile(r"\w+(?:[ \t]+\w+)*")
_TERMS = re.compile(r"\b(?:" + "|".join(re.escape(p) for p in sorted(_SLANG, key=len, reverse=True))
                    + r")\b", re.IGNORECASE)


def restore_accents(text: str) -> str:
    return _SPAN.sub(_restore_span, unicodedata.normalize("NFC", text))


def normalize_review(text: str) -> str:
    text = unicodedata.normalize("NFC", text).rstrip("\\").strip()
    restored = restore_accents(text)
    restored = re.sub(r"\bgiật[\s,/-]+lag\b", "giật lag", restored, flags=re.IGNORECASE)
    return _TERMS.sub(lambda m: _SLANG.get(m.group().lower(), m.group()), restored)
