"""ONE source of the secret patterns: what looks like a key, a token or a password.

The studio (the project profile, its Q&A, the API, the generator) and the privacy scan of the two
packages (scripts/quet-rieng-tu.py) must catch the same things, so the list lives here.

- `KEYS` is, line for line, the `KEYS` list of scripts/quet-rieng-tu.py (labels without
  diacritics, as there). Everything the package scan catches in a file, the studio catches in a
  profile. The scan scripts may import it from here (one source); until then a test keeps the two
  lists equal.
- `STUDIO_VALUE_PATTERNS` are the studio's extra shapes: shorter token bodies, `Bearer ...`, JWT,
  `user:password@` in a URL (with or without a scheme), webhooks and bot tokens whose secret sits in
  the path (Slack, Telegram, Discord). Two shapes are code, not a regex: a secret parameter in a URL
  query (`?access_token=`, `&key=`) and a `name=value` / `name: value` pair inside free text
  (`password=...`, `secret: ...`); a regex for them is quadratic on long words.
- `scan_secrets` is the ONE function that looks for them. It runs on the RAW decoded JSON tree
  (before `str()`, before pydantic), keys AND values, at any depth (nested objects, list items),
  and reports only a SAFE location: the path of the field with every key that looks like a secret
  replaced by its position (`voice.<khoá #1>`). It never returns the data it found.

Cost: LINEAR in the size of the input, and the size is checked FIRST. A string longer than its
field allows, a key longer than `MAX_KEY_LEN`, or a tree larger than `TOTAL_LIMIT` characters is a
hit of kind "toolong" / "toolarge" and no pattern runs on it. Every pattern is built to be linear:
a lookbehind keeps a match from starting in the middle of a run, there is no nested quantifier.

Only for DETECTION a text is also looked at after NFKC (full-width letters, "mật khẩu" in NFD) and
after dropping format and control characters (zero-width space, soft hyphen); the value that is
stored is never changed by it.
"""

import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import unquote

# --- the package scan's list (scripts/quet-rieng-tu.py, KEYS) ----------------------------------
KEYS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("khoa sk-", re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{20,}")),
    ("khoa AIza", re.compile(r"(?<![A-Za-z0-9])AIza[0-9A-Za-z_-]{30,}")),
    (
        "token GitHub ghp_/gho_/ghu_/ghs_/ghr_",
        re.compile(r"(?<![A-Za-z0-9])gh[pousr]_[A-Za-z0-9]{30,}"),
    ),
    ("token GitHub github_pat_", re.compile(r"(?<![A-Za-z0-9])github_pat_[A-Za-z0-9_]{40,}")),
    ("token Slack xox", re.compile(r"(?<![A-Za-z0-9])xox[abprs]-[A-Za-z0-9-]{10,}")),
    ("khoa AWS AKIA", re.compile(r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}(?![A-Za-z0-9])")),
    (
        "khoa rieng PEM",
        re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY"),
    ),
    (
        "gan bi mat truc tiep",
        re.compile(
            r"(?i)\b(?:api[_-]?key|secret|token|password|passwd)\b\s*[:=]\s*[\"'][A-Za-z0-9_\-/+=]{16,}[\"']"
        ),
    ),
)

# --- what only the studio looks for (regex, all linear) ----------------------------------------
STUDIO_VALUE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("sk- ngan", re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_\-]{16,}")),
    ("AIza ngan", re.compile(r"(?<![A-Za-z0-9])AIza[0-9A-Za-z_\-]{20,}")),
    ("ghp_ ngan", re.compile(r"(?<![A-Za-z0-9])gh[pousr]_[A-Za-z0-9]{20,}")),
    ("github_pat_ ngan", re.compile(r"(?<![A-Za-z0-9])github_pat_[A-Za-z0-9_]{20,}")),
    ("xox", re.compile(r"(?<![A-Za-z0-9])xox[abprs]-[A-Za-z0-9\-]{10,}")),
    ("AKIA", re.compile(r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}")),
    ("PEM", re.compile(r"-----BEGIN [A-Z ]{0,20}PRIVATE KEY")),
    ("Bearer", re.compile(r"(?i)(?<![A-Za-z0-9])bearer\s+[A-Za-z0-9._~+/=\-]{8,}")),
    (
        "JWT",
        re.compile(
            r"(?<![A-Za-z0-9_\-])eyJ[A-Za-z0-9_\-]{8,}+\.[A-Za-z0-9_\-]{8,}+\.[A-Za-z0-9_\-]*+"
        ),
    ),
    ("user:pass@ trong URL", re.compile(r"(?<!/)//[^/\s:@]+:[^/\s@]+@")),
    (
        "webhook Slack",
        re.compile(r"hooks\.slack\.com/(?:services|workflows|triggers)/[A-Za-z0-9_\-/]{20,}"),
    ),
    ("bot Telegram trong URL", re.compile(r"api\.telegram\.org/bot[0-9]{5,}:[A-Za-z0-9_\-]{20,}")),
    ("token Telegram", re.compile(r"(?<![A-Za-z0-9])[0-9]{8,10}:AA[A-Za-z0-9_\-]{30,}")),
    (
        "webhook Discord",
        re.compile(r"discord(?:app)?\.com/api/webhooks/[0-9]{5,}/[A-Za-z0-9_\-]{20,}"),
    ),
)

# A word that names a secret. Whole-word on the alphanumeric side ("tokenizer", "design" are not).
_NAME = (
    r"(?<![A-Za-z0-9])(?:passw(?:or[dt]|d)?|pwd|secrets?|tokens?|api[_\- ]?key|apikey|"
    r"private[_\- ]?key|credentials?|authorization|mật[_ ]?khẩu|mat[_ ]?khau)(?![A-Za-z0-9])"
)
# name, up to 40 more word characters (access_token, password_hash), a separator, a value. The name
# is a literal, so a match can only start at a name; the tail is bounded, so no start rescans
# a word.
_PAIR = re.compile(r"(?i)" + _NAME + r"[\w.\-]{0,40}\s*[:=]\s*\S")
_BARE_KEY_PAIR = re.compile(r"(?i)(?<![A-Za-z0-9_])key\s*=\s*\S")
_URL_PARAM = re.compile(r"[?&;#]([\w.\-%]+)=([^&\s#]+)")
_SECRET_PARAM_PARTS = frozenset(
    {
        "token", "tokens", "key", "keys", "apikey", "passwd", "password", "passwords", "pwd",
        "pass", "secret", "secrets", "auth", "authorization", "credential", "credentials",
        "signature", "sig",
    }
)  # fmt: skip
_SECRET_PARAM_SUFFIXES = (
    "token", "secret", "password", "passwd", "apikey", "secretkey", "privatekey", "accesskey",
    "authkey", "credential", "credentials",
)  # fmt: skip

# A key (field name) that names a secret. key / pin / auth count only as the whole name or as its
# last word ("gemini_key"), so "key_frame_ms" and "pin_top" are ordinary names.
SECRET_KEY_NAME = re.compile(
    r"secret|token|passw|api[_\- ]?key|apikey|private[_\- ]?key|credential|cookie|bearer|"
    r"mật[_ ]?khẩu|mat[_ ]?khau|khoá|khóa|^(?:key|pin|auth|authorization)$|[_\- ](?:key|pin|auth)$",
    re.IGNORECASE,
)

ALL_VALUE_PATTERNS = tuple(pattern for _, pattern in KEYS + STUDIO_VALUE_PATTERNS)
MAX_KEY_SHOWN = 60  # a longer key is never shown in a location
MAX_KEY_LEN = 200  # a longer key is refused without looking at it
DEFAULT_TEXT_LIMIT = 2000
TOTAL_LIMIT = 64 * 1024  # characters of a whole tree (keys and values)
MAX_NODES = 5000
MAX_SCAN_TEXT = TOTAL_LIMIT  # a text longer than this is "too long to look at" = refused
MAX_HITS = 50


def fold(text: str) -> str:
    """The text as it is READ for detection: NFKC, without format characters (zero-width space,
    soft hyphen...) and control characters. Never used for what is stored."""
    normal = unicodedata.normalize("NFKC", text)
    return "".join(
        ch
        for ch in normal
        if unicodedata.category(ch) != "Cf"
        and not (unicodedata.category(ch) == "Cc" and ch not in "\t\n\r")
    )


def _candidates(text: str) -> tuple[str, ...]:
    forms = [text]
    if not text.isascii():
        forms.append(fold(text))
    if "%" in text:
        forms.extend(unquote(form) for form in list(forms))
    return tuple(dict.fromkeys(forms))


def _param_is_secret(name: str) -> bool:
    parts = [part for part in re.split(r"[_\-.]+", unquote(name).lower()) if part]
    return any(
        part in _SECRET_PARAM_PARTS or part.endswith(_SECRET_PARAM_SUFFIXES) for part in parts
    )


def _has_secret_param(text: str) -> bool:
    return any(_param_is_secret(match.group(1)) for match in _URL_PARAM.finditer(text))


def _has_secret_pair(text: str) -> bool:
    """A "name=value" or "name: value" where the name is a secret word (password, secret, token,
    api key...) or a bare "key=value"."""
    return bool(_PAIR.search(text) or _BARE_KEY_PAIR.search(text))


def looks_like_secret_key(name: str) -> bool:
    if len(name) > MAX_KEY_LEN:
        return False
    return any(SECRET_KEY_NAME.search(form) for form in _candidates(name))


def looks_like_secret_value(text: str) -> bool:
    """True when `text` (as it is, folded, or percent-decoded) matches any secret shape. A text
    too long to look at counts as one (refused)."""
    if len(text) > MAX_SCAN_TEXT:
        return True
    for form in _candidates(text):
        if any(pattern.search(form) for pattern in ALL_VALUE_PATTERNS):
            return True
        if _has_secret_param(form) or _has_secret_pair(form):
            return True
    return False


def safe_part(part: object, position: int | None = None, *, check_name: bool = True) -> str:
    """A key or location part that may be shown: the text itself, unless it looks like a secret
    (its value shape, and with `check_name` its name too), is very long or holds control
    characters; then `<khoá #N>` (N = position) or `<khoá ẩn>`."""
    if isinstance(part, int):
        return f"[{part}]"
    text = str(part)
    hidden = (
        len(text) > MAX_KEY_SHOWN
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in text)
        or looks_like_secret_value(text)
        or (check_name and looks_like_secret_key(text))
    )
    if not hidden:
        return text
    return f"<khoá #{position + 1}>" if position is not None else "<khoá ẩn>"


@dataclass(frozen=True)
class SecretHit:
    location: str  # safe: the path of the field, hidden keys by position
    kind: str  # "key", "value", "toolong" (over its limit) or "toolarge" (the whole tree)
    limit: int = 0  # the limit that was passed, for "toolong" / "toolarge"


def _join(path: str, label: str) -> str:
    if label.startswith("["):
        return f"{path}{label}"
    return f"{path}.{label}" if path else label


def _too_large(raw: object, total_limit: int, max_nodes: int) -> bool:
    """True when the tree holds more than `total_limit` characters or `max_nodes` nodes. Counts
    only; no pattern runs."""
    total = 0
    nodes = 0
    stack = [raw]
    while stack:
        node = stack.pop()
        nodes += 1
        if nodes > max_nodes:
            return True
        if isinstance(node, str):
            total += len(node)
        elif isinstance(node, Mapping):
            for key, item in node.items():
                total += len(str(key))
                stack.append(item)
        elif isinstance(node, (list, tuple)):
            stack.extend(node)
        if total > total_limit:
            return True
    return False


def scan_secrets(
    raw: object,
    *,
    limits: Mapping[str, int] | None = None,
    default_limit: int = DEFAULT_TEXT_LIMIT,
    total_limit: int = TOTAL_LIMIT,
    max_nodes: int = MAX_NODES,
) -> list[SecretHit]:
    """Every key and value of the decoded JSON tree `raw` that looks like a secret, at any depth,
    plus every string over its limit (`limits`: top-level key -> longest text; else
    `default_limit`) and a tree over `total_limit` characters.

    Call it on the tree as it came in, before any conversion. It never returns the data itself,
    only where it is. The sizes are checked before any pattern runs, so the time is linear.
    """
    if _too_large(raw, total_limit, max_nodes):
        return [SecretHit("", "toolarge", total_limit)]
    hits: list[SecretHit] = []
    stack: list[tuple[object, str, int]] = [(raw, "", default_limit)]
    while stack and len(hits) < MAX_HITS:
        node, path, limit = stack.pop()
        children: list[tuple[object, str, int]] = []
        if isinstance(node, Mapping):
            for position, (key, item) in enumerate(node.items()):
                name = str(key)
                where = _join(path, safe_part(name, position))
                child_limit = (limits or {}).get(name, default_limit) if not path else limit
                if len(name) > MAX_KEY_LEN:
                    hits.append(SecretHit(where, "toolong", MAX_KEY_LEN))
                elif looks_like_secret_key(name) or looks_like_secret_value(name):
                    hits.append(SecretHit(where, "key"))
                elif isinstance(item, str):
                    _check_text(item, where, child_limit, hits)
                if not isinstance(item, str):
                    children.append((item, where, child_limit))
        elif isinstance(node, (list, tuple)):
            for index, item in enumerate(node):
                where = _join(path, f"[{index}]")
                if isinstance(item, str):
                    _check_text(item, where, limit, hits)
                else:
                    children.append((item, where, limit))
        elif isinstance(node, str) and node is raw:
            _check_text(node, path, limit, hits)
        stack.extend(reversed(children))
    return hits


def _check_text(text: str, where: str, limit: int, hits: list[SecretHit]) -> None:
    if len(text) > limit:
        hits.append(SecretHit(where, "toolong", limit))
    elif looks_like_secret_value(text):
        hits.append(SecretHit(where, "value"))
