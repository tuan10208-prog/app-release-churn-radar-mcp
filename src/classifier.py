#!/usr/bin/env python3
"""Deterministic 7-class English complaint classifier with language gate and clause-local negation handling."""

from __future__ import annotations

from dataclasses import dataclass
import re

CATEGORIES: tuple[str, ...] = (
    "crash_freeze",
    "auth_login",
    "billing_paywall",
    "ads_ux",
    "perf_battery",
    "sync_data",
    "feature_removal",
)
UNCLASSIFIED = "unclassified"

_CLAUSE_SPLIT_RE = re.compile(
    r"(?:[.!?;:\n,]+|\b(?:but|however|though|although|yet|whereas|while)\b)",
    re.IGNORECASE,
)

# Negators preceding a problem noun/verb within the same clause.
_PRE_NEGATOR_RE = re.compile(
    r"\b(?:no|not|never|zero|without|hardly|barely|seldom|rarely|neither|nor|"
    r"don't|dont|doesn't|doesnt|didn't|didnt|won't|wont|wouldn't|wouldnt|"
    r"can't|cant|cannot|couldn't|couldnt|haven't|havent|hasn't|hasnt|hadn't|hadnt|"
    r"isn't|isnt|aren't|arent|wasn't|wasnt|weren't|werent|"
    r"free\s+of|devoid\s+of|fixed(?:\s+the|\s+all|\s+my)?|resolved(?:\s+the)?|"
    r"eliminated|stopped|no\s+longer)\b",
    re.IGNORECASE,
)

# Post-negators appearing shortly after a problem noun inside the same clause.
_POST_NEGATOR_RE = re.compile(
    r"^(?:\s*-?\s*free\b|"
    r"(?:\s+(?:issues?|problems?|bugs?|glitches?|errors?))?"
    r"(?:\s+(?:is|are|was|were|has\s+been|have\s+been|seems?))?"
    r"(?:\s+(?:now|finally|already|completely|totally|all))?"
    r"\s+(?:gone|fixed|resolved|solved|stopped|fine)\b)",
    re.IGNORECASE,
)

# Past-habit or explicit resolution prefix immediately governing a problem predicate (negates even inherently_negative rules).
_PAST_HABIT_PREFIX_RE = re.compile(
    r"\b(?:used\s+to|previously|formerly)\s+"
    r"(?:(?:always|constantly|frequently|often|randomly|sometimes|just|really|so|very|too|be|get|have)\s+){0,2}$",
    re.IGNORECASE,
)
_PRE_FIXED_PREFIX_RE = re.compile(
    r"\b(?:fixed|resolved|solved|eliminated|stopped)(?:\s+(?:the|all|my|this|that|those))?\s+$",
    re.IGNORECASE,
)

# Guard phrases indicating smooth or resolved operation rather than active failure in the same clause.
_SMOOTH_OP_RE = re.compile(
    r"\b(?:no\s+(?:issues?|problems?|trouble|bugs?|glitches?|errors?)|"
    r"never\s+(?:fails?|failed)|works?\s+(?:fine|great|well|perfectly|smoothly|seamlessly)(?:\s+now)?|"
    r"without\s+(?:any\s+)?(?:issues?|problems?|trouble|errors?)|"
    r"(?:the\s+)?(?:app|it|everything)\s+is\s+now\s+(?:fine|fixed|resolved|working|great|good|ok|okay)|"
    r"is\s+now\s+(?:fixed|resolved|fine)|now\s+(?:fixed|resolved))\b",
    re.IGNORECASE,
)

# Review-level resolution banners (e.g. "(AS OF DEC 9TH, THE APP IS NOW FINE) ..." or "UPDATE: fixed now! ...")
# and closing resolution clauses ("... now fixed!").
_OPENING_RESOLVED_BANNER_RE = re.compile(
    r"^\s*(?:\([^()]{0,90}\b(?:(?:the\s+)?app\s+is\s+(?:now\s+)?fine|is\s+now\s+(?:fine|fixed|resolved|working)|"
    r"now\s+(?:fixed|resolved)|fixed\s+now|all\s+fixed)\b[^()]*\)|"
    r"(?:update|edit)\s*[:\-]\s*(?:(?!(?:\bbut\b|\bhowever\b))[^.!?\n]){0,90}?"
    r"\b(?:(?:the\s+)?app\s+is\s+(?:now\s+)?fine|"
    r"is\s+now\s+(?:fine|fixed|resolved|working)|now\s+(?:fixed|resolved)|fixed\s+now|all\s+fixed|"
    r"fixed\s+(?:it|the\s+\w+)|issue\s+(?:is\s+)?resolved)\b)",
    re.IGNORECASE,
)
_CONTRASTIVE_CONTINUATION_RE = re.compile(
    r"^\s*[,;.\-!]*\s*\b(?:but|however|except|although|though|yet|still)\b",
    re.IGNORECASE,
)
_CLOSING_RESOLVED_CLAUSE_RE = re.compile(
    r"\b(?:now\s+(?:fixed|resolved)|fixed\s+now|all\s+fixed(?:\s+now)?|"
    r"(?:the\s+)?(?:app|it|everything|issue|problem|bug)\s+(?:is|has\s+been)\s+(?:now\s+|finally\s+)?(?:fine|fixed|resolved|solved))\b",
    re.IGNORECASE,
)
_UNRESOLVED_QUALIFIER_RE = re.compile(
    r"\b(?:still|not\s+fixed|isn'?t\s+fixed|aren'?t\s+fixed|never\s+fixed|not\s+resolved)\b",
    re.IGNORECASE,
)

# Glowing praise & free-tier comparison guards so 5-star fan reviews ("I love Spotify! Regular version has ads...")
# do not false-positive as churn complaints.
_GLOWING_PRAISE_RE = re.compile(
    r"\b(?:i\s+love|love\s+(?:this|the|it|spotify|using)|best\s+app|amazing(?:\s+app)?|awesome(?:\s+app)?|"
    r"fantastic|excellent|flawless(?:ly)?|works?\s+(?:great|perfectly|flawlessly)|"
    r"5\s*stars?|five\s*stars?|highly\s+recommend|favou?rite\s+app)\b",
    re.IGNORECASE,
)
_FREE_TIER_CAVEAT_CLAUSE_RE = re.compile(
    r"\b(?:regular|free|basic|standard|non[-\s]?premium)\s+(?:version|tier|plan|app|spotify|account|mode)\b",
    re.IGNORECASE,
)
_PREMIUM_PRAISE_RE = re.compile(
    r"\b(?:(?:premium|pro|plus|paid(?:\s+version)?)\s+(?:is|works?)\s+"
    r"(?:so\s+|really\s+|very\s+|totally\s+|well\s+)?(?:great|amazing|awesome|fantastic|perfect|worth(?:\s+it)?|good|nice|ad[-\s]?free)|"
    r"worth\s+every\s+penny)\b",
    re.IGNORECASE,
)

_AD_NOUN_TOKEN = r"(?:ads?|adds|adverts?|advertisements?|commercials?|pop[\s-]?ups?)(?!\s*(?:-?\s*free|block\w*))\b"

# Unambiguous ASCII non-English tokens across ES/PT/FR/DE/ID/TL/VI.
_NON_ENGLISH_STRONG_MARKERS: frozenset[str] = frozenset(
    {
        "não", "nao", "muito", "travando", "funciona", "anuncios", "publicidad", "basura",
        "siempre", "cuando", "porque", "desde", "ahora", "tengo", "tiene", "bueno", "malo",
        "trop", "publicite", "ecran", "toujours", "depuis", "jamais", "marche", "merci",
        "funktioniert", "werbung", "stuerzt", "immer", "wieder", "leider", "sehr", "nicht",
        "tidak", "bisa", "banget", "lemot", "iklan", "bagus", "susah", "eror", "aplikasi",
        "hindi", "naman", "walang", "hirap", "kasi", "puro", "gumagana", "palagi",
        "khong", "duoc", "quang", "cao", "nhieu", "loi", "ung", "dung", "rat", "dang",
    }
)
_NON_ENGLISH_WEAK_MARKERS: frozenset[str] = frozenset(
    {
        "el", "la", "los", "las", "muy", "pero", "para", "una", "esta", "est", "avec",
        "pour", "pas", "mais", "cest", "und", "ist", "das", "ein", "auch", "yang", "dan",
        "ini", "itu", "nya", "ang", "mga", "ako", "lang", "na", "sa", "ko", "ng",
        "tapi", "sering", "lalu", "como", "mas", "sin", "con", "su", "eu", "voce", "sem",
    }
)
_ENGLISH_FUNCTION_WORDS: frozenset[str] = frozenset(
    {
        "the", "and", "is", "are", "was", "were", "it", "this", "that", "to", "for",
        "with", "but", "not", "no", "my", "app", "update", "after", "when", "every",
        "time", "on", "in", "of", "from", "have", "has", "cant", "can't", "wont", "won't",
        "doesnt", "doesn't", "keeps", "keep", "please", "fix", "now", "very", "too",
    }
)
_WORD_RE = re.compile(r"[A-Za-z']+")


@dataclass(frozen=True)
class _PatternRule:
    regex: re.Pattern[str]
    weight: int = 2
    inherently_negative: bool = False  # True for idioms containing 'not'/'cant'/'wont' as part of the failure itself


_CATEGORY_RULES: dict[str, tuple[_PatternRule, ...]] = {
    "crash_freeze": (
        _PatternRule(re.compile(r"\b(?:crash(?:es|ed|ing)?|force[\s-]?clos(?:e[sd]?|ing)|fc)\b", re.I), 3),
        _PatternRule(re.compile(r"\b(?:freez(?:e[sd]?|ing)|froze|unresponsive|hang(?:s|ing)?|stuck\s+on\s+(?:loading|splash|screen))\b", re.I), 3),
        _PatternRule(re.compile(r"\b(?:black|white|blank)\s+screen\b", re.I), 3),
        _PatternRule(re.compile(r"\b(?:keeps?\s+(?:closing|crashing|freezing|stopping)|won't\s+(?:open|launch|start|load)|doesn't\s+(?:open|launch|start)|unable\s+to\s+open)\b", re.I), 3, True),
        _PatternRule(re.compile(r"\b(?:crashes?\s+on\s+(?:startup|launch|open)|instant\s+crash|app\s+died)\b", re.I), 3),
    ),
    "auth_login": (
        _PatternRule(re.compile(r"\b(?:can't|cannot|unable\s+to|won't\s+let\s+me|failed\s+to)\s+(?:log\s*in(?:to)?|sign\s*in(?:to)?|authenticate|verify)\b", re.I), 3, True),
        _PatternRule(re.compile(r"\b(?:keeps?\s+logging\s+(?:me\s+)?out|logged\s+(?:me\s+)?out|log(?:s|ged)?\s+out\s+(?:constantly|randomly|every))\b", re.I), 3, True),
        _PatternRule(re.compile(r"\b(?:login|sign[\s-]?in|2fa|two[\s-]?factor|otp|verification\s+code|passkey|sso|oauth|password\s+reset|biometric|face\s*id)\s+(?:(?:is|are|was|were|still)\s+)?(?:broken|bug|error|issue|fails?|failed|loop|stuck|not\s+working)\b", re.I), 3),
        _PatternRule(re.compile(r"\b(?:locked\s+out\s+of\s+(?:my\s+)?account|account\s+(?:locked|suspended|inaccessible)|login\s+loop|stuck\s+on\s+(?:login|sign[\s-]?in)|invalid\s+session|session\s+expired)\b", re.I), 3),
    ),
    "billing_paywall": (
        _PatternRule(re.compile(r"\b(?:charged\s+(?:twice|multiple|after\s+cancel)|double[\s-]?charged|unauthorized\s+charge|scam\s+subscription|stole\s+my\s+money|won't\s+(?:refund|cancel)|unable\s+to\s+cancel|can't\s+cancel)\b", re.I), 3, True),
        _PatternRule(re.compile(r"\b(?:paywall(?:ed)?|behind\s+(?:a\s+|the\s+)?(?:\w+\s+)?paywalls?|subscription\s+(?:required|forced|trap|broken|not\s+recognized)|restore\s+purchase(?:s)?\s+(?:failed|broken|doesn't\s+work)|can't\s+restore\s+purchase)\b", re.I), 3, True),
        _PatternRule(re.compile(r"\b(?:overpriced|price\s+hike|tripled\s+the\s+price|cancelled?\s+but\s+still\s+charged|forced\s+to\s+pay|greedy\s+monetization|free\s+tier\s+gutted)\b", re.I), 3),
        _PatternRule(re.compile(r"\b(?:billing\s+(?:error|issue|bug)|payment\s+(?:failed|errors?|declined)|auto[\s-]?renew(?:ed)?\s+without)\b", re.I), 2),
    ),
    "ads_ux": (
        _PatternRule(re.compile(r"\b(?:too\s+many\s+ads|full\s+of\s+ads|non[\s-]?stop\s+ads|constant\s+ads|unskippable\s+ads?|forced\s+ads?|intrusive\s+ads?|ad\s+spam|pop[\s-]?up\s+ads?|video\s+ads?\s+every)\b", re.I), 3),
        _PatternRule(re.compile(r"\b(?:ads?\s+(?:everywhere|after\s+every|every\s+\d+|cover(?:ing)?\s+the\s+screen|blocking|freeze))\b", re.I), 3),
        _PatternRule(re.compile(r"\b(?:ads?|commercials?|pop[\s-]?ups?|sponsored\s+spam)\b", re.I), 1),
        _PatternRule(re.compile(r"\b(?:awful\s+ui|terrible\s+ui|cluttered\s+ui|unusable\s+interface|ux\s+(?:ruined|horrible|broken)|dark\s+pattern)\b", re.I), 2),
    ),
    "perf_battery": (
        _PatternRule(re.compile(r"\b(?:battery\s+drain(?:ing)?|drains?\s+(?:my\s+|the\s+)?battery|kills?\s+(?:my\s+)?battery|overheat(?:s|ing)?|phone\s+(?:gets?\s+hot|heats?\s+up)|cpu\s+usage|memory\s+leak|ram\s+hog)\b", re.I), 3),
        _PatternRule(re.compile(r"\b(?:lag(?:s|gy|ging)?|stutter(?:s|ing)?|sluggish|unbearably\s+slow|takes?\s+forever\s+to\s+load|slow\s+(?:loading|startup|performance)|frame\s+drops?)\b", re.I), 2),
    ),
    "sync_data": (
        _PatternRule(re.compile(r"\b(?:won't\s+sync|doesn't\s+sync|not\s+syncing|stopped\s+syncing|failed\s+to\s+sync|unable\s+to\s+sync|sync\s+(?:broken|failed|error|issue|problem|broken))\b", re.I), 3, True),
        _PatternRule(re.compile(r"\b(?:lost\s+(?:all\s+)?(?:my\s+)?(?:data|notes|playlists?|history|progress|streaks?|saved|bookmarks?|files)|data\s+loss|deleted\s+my\s+(?:data|notes|history|playlists?)|wiped\s+my\s+(?:data|progress)|backup\s+(?:failed|broken|corrupted))\b", re.I), 3, True),
        _PatternRule(re.compile(r"\b(?:offline\s+(?:mode|downloads?)\s+(?:broken|gone|stopped|not\s+working)|not\s+saving|changes\s+disappear(?:ed)?)\b", re.I), 3, True),
    ),
    "feature_removal": (
        _PatternRule(re.compile(r"\b(?:remov(?:e[sd]?|ing)\s+(?!(?:[a-z0-9'-]+\s+){0,5}" + _AD_NOUN_TOKEN + r")(?:the\s+|my\s+)?[a-z0-9_\s]{2,25}|(?:took\s+away|got\s+rid\s+of)(?!\s+(?:[a-z0-9'-]+\s+){0,5}" + _AD_NOUN_TOKEN + r")|stripped\s+out|deprecated|dropped\s+support\s+for|no\s+longer\s+(?:has|have|supports?|works?\s+with|allows?|available|offered|included|possible|there))\b", re.I), 3, True),
        _PatternRule(re.compile(r"\b(?:ruined\s+with\s+(?:the\s+)?(?:new|latest)\s+update|downgrade(?:d)?\s+in\s+(?:new|latest)\s+update|bring\s+back\s+(?:the\s+)?(?:old|classic)|missing\s+(?:old|previous)\s+feature|broke\s+(?:what\s+worked|existing\s+features?))\b", re.I), 3),
    ),
}


# Recall extension (v0.2): common paraphrases of each complaint family. Same engine, same negation handling.
# Rules are intentionally phrase-level (verb + object), never a bare keyword, to keep precision high.
_DATA_NOUN = (
    r"(?:data|notes?|playlists?|history|progress|streaks?|bookmarks?|favou?rites?|recipes?|files?|photos?|"
    r"downloads?|library|settings|songs?|messages|chats?|documents?|saves?|saved\s+\w+|everything\s+i\s+\w+)"
)
_EXTRA_RULES: dict[str, tuple[_PatternRule, ...]] = {
    "crash_freeze": (
        _PatternRule(re.compile(r"\b(?:closes|quits|exits|shuts?\s+(?:itself\s+)?down|restarts)\s+(?:by\s+itself|on\s+me|on\s+its\s+own|randomly|suddenly|immediately|unexpectedly|every\s+time|out\s+of\s+nowhere)\b", re.I), 3),
        _PatternRule(re.compile(r"\b(?:force[\s-]?stops?|frozen|keeps?\s+(?:quitting|restarting|shutting\s+down))\b", re.I), 3),
    ),
    "auth_login": (
        _PatternRule(re.compile(r"\b(?:asks?|prompts?|makes?|forces?)\s+(?:me\s+)?to\s+(?:sign|log)\s*in\s+again\b|\b(?:signing|logging|signs|logs)\s+me\s+out\b|\bsigned\s+me\s+out\b", re.I), 3, True),
        _PatternRule(re.compile(r"\b(?:can't|cannot|unable\s+to|couldn't)\s+(?:get\s+(?:past|through|beyond|into|in)|access)\s+(?:the\s+|my\s+)?(?:login|sign[\s-]?in|account)\b", re.I), 3, True),
        _PatternRule(re.compile(r"\b(?:verification|confirmation|security|authentication|auth|login|sms)\s+(?:code|email|link)\s+(?:never\s+(?:arrives?|comes?|came|works?)|(?:does|did)n'?t\s+(?:arrive|come|work)|fails?|not\s+(?:arriving|working))\b", re.I), 3, True),
        _PatternRule(re.compile(r"\b(?:two[\s-]?factor|2fa|otp|mfa)\s+(?:code\s+|sms\s+)?(?:fails?|failed|never|doesn'?t|not\s+work)", re.I), 3, True),
        _PatternRule(re.compile(r"\bsays?\s+(?:my\s+)?(?:password|credentials?|login|pin)\s+(?:is\s+)?(?:wrong|incorrect|invalid)\b|\binvalid\s+(?:credentials?|password|login)\b|\b(?:wrong|incorrect)\s+password\b", re.I), 3),
        _PatternRule(re.compile(r"\b(?:login|sign[\s-]?in)\s+(?:screen|page)\s+(?:loads?\s+forever|spins?|hangs?|freez\w+|never\s+loads?|is\s+stuck|keeps\s+loading|won't\s+load)", re.I), 3, True),
        _PatternRule(re.compile(r"\b(?:human\s+verification|stuck\s+(?:on|with|at|in)\s+(?:the\s+)?(?:human\s+|account\s+|email\s+|phone\s+|security\s+|robot\s+)?verification|(?:verification|verify)\s+(?:loop|stuck|impossible)|captcha)\b", re.I), 3),
        _PatternRule(re.compile(r"\b(?:can'?t|cannot|couldn'?t|unable\s+to|won'?t\s+let\s+me)\s+(?:pass|solve|complete|get\s+past)\s+(?:the\s+)?(?:captcha|human\s+verification|verification)\b", re.I), 3, True),
    ),
    "billing_paywall": (
        _PatternRule(re.compile(r"\b(?:charged|billed)\s+(?:me\s+)?(?:for\s+)?(?:an?\s+)?(?:full\s+|whole\s+)?(?:year|month|\$\s?\d[\d.,]*|again|twice|double|after|even|without|unexpectedly)\b", re.I), 3),
        _PatternRule(re.compile(r"\b(?:refunds?\s+(?:requests?\s+)?(?:ignored|denied|refused|rejected)|no\s+refund|waiting\s+(?:on|for)\s+(?:a\s+|my\s+)?refund|refus\w+\s+to\s+refund)\b", re.I), 3, True),
        _PatternRule(re.compile(r"\b(?:needs?|requires?)\s+(?:a\s+)?(?:premium|paid|pro)\s+(?:subscription|plan|version|account|membership)\b|\bpremium[\s-]only\b|\bused\s+to\s+be\s+free\b|\block(?:s|ed)\s+(?:half\s+|most\s+|many\s+)?(?:of\s+)?(?:the\s+)?(?:features?|content)\b", re.I), 3),
        _PatternRule(re.compile(r"\b(?:price\s+(?:went\s+up|increase[sd]?|jumped|doubled)|(?:way\s+|far\s+)?too\s+(?:expensive|pricey|costly)|(?:so|very|really|super|insanely|way)\s+(?:expensive|pricey)|raised\s+(?:the\s+)?prices?)\b", re.I), 3),
        _PatternRule(re.compile(r"\b(?:subscription\s+)?(?:auto[\s-]?)?renew(?:ed|s)\s+without\b", re.I), 3),
        _PatternRule(re.compile(r"\b(?:can'?t|cannot|couldn'?t|unable\s+to|won'?t\s+let\s+me)\s+(?:(?:buy|purchase|get|pay\s+for|renew)\s+(?:a\s+|the\s+|my\s+)?(?:subscription|premium|pro|plan|membership)|subscribe)\b", re.I), 3, True),
        _PatternRule(re.compile(r"\b(?:payment\s+(?:errors?|failed|fails?|failure|declined|issues?|problems?|not\s+working|method\s+(?:error|failed|broken|not\s+working))|card\s+payments?\b[^.!?;]{0,35}\b(?:errors?|fail\w*|declin\w*|reject\w*|broken|issues?|problems?)|(?:error|issue|problem|trouble)\s+with\s+(?:my\s+)?(?:card\s+)?payments?)\b", re.I), 3),
        _PatternRule(re.compile(r"\b(?:(?:card\s+)?payments?\s+(?:(?:is|are|was|were)\s+not|(?:doesn'?t|don'?t|isn'?t|aren'?t|won'?t))\s+work\w*|(?:no|without|missing|doesn'?t\s+(?:accept|support|take))\s+card\s+payments?)\b", re.I), 3, True),
        _PatternRule(re.compile(r"\b(?:everything|every\s+(?:single\s+)?feature|almost\s+everything|literally\s+everything)\s+(?:is|became|requires?|needs?)\s+(?:now\s+)?(?:a\s+|an\s+)?(?:premium|paid|pro|vip|paywalled|subscription)(?:\s+(?:feature|only|plan|tier))?\b", re.I), 3),
        _PatternRule(re.compile(r"\b(?:have\s+to|had\s+to|must|need\s+to|gotta|forced?\s+(?:me\s+|you\s+|us\s+)?to)\s+(?:get|buy|purchase|pay\s+for|have)\s+(?:a\s+|the\s+)?(?:paid\s+|premium\s+)?(?:subscription|membership|premium|plan)\b", re.I), 3),
    ),
    "ads_ux": (
        _PatternRule(re.compile(r"\b(?:a\s+lot\s+of|lots\s+of|tons\s+of|loads\s+of|so\s+much|too\s+much)\s+(?:ads|adverts?|advertisements|commercials?)\b|\b(?:remov(?:e|ing)|get\s+rid\s+of|stop\s+(?:showing|playing))\s+(?:[a-z0-9'-]+\s+){0,5}" + _AD_NOUN_TOKEN, re.I), 3),
        _PatternRule(
            re.compile(
                r"\b(?:too\s+many|so\s+many|way\s+too\s+many|a\s+lot\s+of|lots\s+of|tons\s+of|loads\s+of|"
                r"full\s+of|constant|endless|non[\s-]?stop|unskippable|forced|intrusive|annoying|obnoxious|"
                r"excessive|pop[\s-]?up)\s+adds\b|"
                r"\b(?:getting|showing|playing|watching|hearing|seeing)\s+(?:so\s+many\s+|too\s+many\s+|constant\s+|still\s+)?adds"
                r"(?=\s*(?:[?!.,;:]|$|\b(?:on|in|after|between|every|while|when|even|again|now|too)\b))|"
                r"\badds\s+(?:everywhere|after\s+every\s+(?:song|track|video|click|tap)|every\s+\d+\s*(?:sec|min|song|track))",
                re.I,
            ),
            3,
        ),
        _PatternRule(re.compile(r"\bmany\s+(?:ads|adverts?|advertisements|commercials?|pop[\s-]?ups?)\b", re.I), 3),
        _PatternRule(re.compile(r"\bads?\s+(?:pops?\s+up|pop\s+up|keeps?\s+(?:popping|interrupting|showing)|interrupt\w*)\b|\b(?:an?\s+)?ad\s+pops\s+up\b", re.I), 3),
        _PatternRule(re.compile(r"\b(?:ads?|adverts?|advertisements?|pop[\s-]?ups?)\s+(?:are\s+)?(?:super\s+|so\s+|very\s+|really\s+)?(?:intrusive|annoying|obnoxious|excessive|unbearable|invasive)\b", re.I), 3),
        _PatternRule(re.compile(r"\bbombard\w*\s+(?:by|with)\s+(?:\w+\s+)?(?:ads?|adverts?|pop[\s-]?ups?|promos?)\b|\b(?:can't|cannot)\s+skip\b[^.]{0,15}\bads?\b|\bads?\b[^.]{0,25}\b(?:can't|cannot)\s+(?:be\s+)?skip", re.I), 3, True),
        _PatternRule(re.compile(r"\b(?:confusing|cluttered|messy|unintuitive|clunky|bloated)\s+(?:and\s+\w+\s+)?(?:layout|ui|ux|interface|design|menus?|navigation)\b|\b(?:layout|ui|ux|interface|design|redesign)\s+(?:is\s+)?(?:a\s+mess|confusing|cluttered|terrible|awful|horrible|unusable)\b|\b(?:buttons?|menus?|options?|controls?)\s+(?:are\s+)?(?:hidden|buried)\b", re.I), 2),
    ),
    "perf_battery": (
        _PatternRule(re.compile(r"\bbattery\s+(?:dies|dying|dead|drain(?:s|ed|ing)?|life\s+is\s+(?:terrible|awful|bad|horrible)|hog)\b|\b(?:uses?|using|eats?|burns?|consumes?|hogs?)\s+(?:up\s+)?(?:a\s+)?(?:ton|lot|loads?|tons|way\s+too\s+much|too\s+much|so\s+much|much)?\s*(?:of\s+)?(?:my\s+|the\s+)?(?:battery|memory|ram|cpu)\b", re.I), 3),
        _PatternRule(re.compile(r"\bphone\s+(?:gets?|getting|becomes?|is)\s+(?:\w+\s+)?(?:hot|warm)\b", re.I), 3),
        _PatternRule(re.compile(r"\b(?:very|extremely|painfully|incredibly|insanely|so|really|super|way\s+too|too|unbearably|ridiculously|noticeably|much)\s+slow(?:er)?\b|\bslow(?:er)?\s+(?:to\s+(?:open|load|start|launch|respond)|since|after|than)\b|\b(?:is|are|feels?|got|gets?|become|became|runs?|running)\s+(?:so\s+|very\s+)?slow(?:er)?\b|\bslows?\s+(?:down\s+)?(?:my|the)\s+(?:whole\s+)?(?:phone|device|tablet|system)\b", re.I), 3),
        _PatternRule(re.compile(r"\btakes?\s+(?:forever|ages|too\s+long|so\s+long|a\s+long\s+time)\s+to\s+(?:load|open|start|launch|respond)\b|\b(?:choppy|janky)\b", re.I), 3),
    ),
    "sync_data": (
        _PatternRule(re.compile(r"\b(?:did(?:n't|\s+not)\s+sync|isn't\s+sync(?:ing)?|(?:doesn't|does\s+not|won't)\s+sync|never\s+sync(?:s|ed)?|sync(?:ing)?\s+(?:keeps?\s+failing|is\s+broken))\b", re.I), 3, True),
        _PatternRule(re.compile(r"\bbackups?\s+(?:keeps?\s+)?(?:failing|fails|failed|broken)\b|\brestore\s+(?:doesn't\s+work|does\s+not\s+work|won't\s+work|fails?|failed|not\s+working)\b|\b(?:can't|cannot|unable\s+to)\s+restore\s+(?:my\s+)?(?:data|backup|account|progress|library|playlists?)\b", re.I), 3, True),
        _PatternRule(re.compile(r"\b(?:lost|lose|losing)\s+(?:all\s+|my\s+|the\s+|your\s+|everything\s*|entire\s+|whole\s+){1,4}(?:\w+\s+)?" + _DATA_NOUN + r"\b", re.I), 3),
        _PatternRule(re.compile(r"\b(?:my\s+(?:\w+\s+){0,2}|all\s+(?:my\s+)?|downloaded\s+|saved\s+|stored\s+|everything\s+i\s+\w+\s+)" + _DATA_NOUN + r"\b[^.!?;]{0,40}?\b(?:vanish(?:ed|es)?|disappear(?:ed|s)?|(?:is|are|was|were|got|went)\s+(?:gone|missing|deleted|erased|wiped|lost|reset)|reset\s+itself|resets\s+itself)\b", re.I), 3),
    ),
    "feature_removal": (
        _PatternRule(re.compile(r"\b(?:is|are|was|were|got|went)\s+(?:now\s+)?(?:gone|missing|removed)\s+(?:after|in|from|since|with)\s+(?:the\s+)?(?:latest|new|last|recent|this|\w+)\s+(?:update|version|release|build)\b", re.I), 3),
        _PatternRule(re.compile(r"\bplease\s+bring\s+(?:\w+\s+)?back\b|\bbring\s+(?:it|this|them|that)\s+back\b|\bdiscontinu(?:ed|ing)\b|\btook\s+out\b", re.I), 3),
        _PatternRule(re.compile(r"\b(?:that|which|what)\s+used\s+to\s+(?:be|have|work|exist)\b|\bdowngrade\b|\bgone\s+from\s+(?:the\s+)?(?:app|settings|menu)\b", re.I), 2),
    ),
}
_CATEGORY_RULES = {cat: _CATEGORY_RULES[cat] + _EXTRA_RULES.get(cat, ()) for cat in _CATEGORY_RULES}


@dataclass(frozen=True)
class ClassificationResult:
    category: str
    categories: tuple[str, ...]
    is_english: bool


def is_probably_english(text: str) -> bool:
    """Deterministic English language gate rejecting non-ASCII scripts and common non-English reviews."""
    cleaned = (text or "").strip()
    if not cleaned:
        return False

    alpha_chars = [ch for ch in cleaned if ch.isalpha()]
    if not alpha_chars:
        return False

    non_ascii_alpha = [ch for ch in alpha_chars if ord(ch) > 127]
    if non_ascii_alpha:
        # Any non-Latin script (CJK, Cyrillic, Arabic, Thai, Hangul, Vietnamese extended 0x1E00..0x1EFF) -> non-English.
        if any(ord(ch) > 0x024F for ch in non_ascii_alpha):
            return False
        words_raw = _WORD_RE.findall(cleaned.lower())
        en_hits = sum(1 for w in words_raw if w in _ENGLISH_FUNCTION_WORDS)
        # Allow a single minor diacritic only inside clearly English prose (e.g. 'café' or 'naïve').
        if len(non_ascii_alpha) >= 2 or en_hits < 3 or len(words_raw) < 7:
            return False

    words = [w.lower() for w in _WORD_RE.findall(cleaned)]
    if not words:
        return False

    strong_hits = sum(1 for w in words if w in _NON_ENGLISH_STRONG_MARKERS)
    weak_hits = sum(1 for w in words if w in _NON_ENGLISH_WEAK_MARKERS)
    en_hits = sum(1 for w in words if w in _ENGLISH_FUNCTION_WORDS)

    if strong_hits >= 1 and en_hits <= strong_hits + 1:
        return False
    if weak_hits >= 2 and weak_hits > en_hits:
        return False
    return True


def _is_match_negated(clause: str, start: int, end: int, *, inherently_negative: bool) -> bool:
    if _SMOOTH_OP_RE.search(clause):
        return True
    prefix_wide = clause[max(0, start - 48) : start]
    if _PAST_HABIT_PREFIX_RE.search(prefix_wide) or _PRE_FIXED_PREFIX_RE.search(prefix_wide):
        return True
    suffix = clause[end : min(len(clause), end + 36)]
    if _POST_NEGATOR_RE.match(suffix):
        return True
    if inherently_negative:
        return False
    prefix = clause[max(0, start - 36) : start]
    if _PRE_NEGATOR_RE.search(prefix):
        return True
    return False


def classify_review(text: str, *, rating: int | None = None) -> ClassificationResult:
    """Deterministically classify an English review into 7 complaint groups (or 'unclassified')."""
    if not is_probably_english(text):
        return ClassificationResult(category=UNCLASSIFIED, categories=(), is_english=False)

    # Guard 5-star reviews: a 5/5 rating represents zero churn intent, preventing fan comparisons
    # ("free unlike Apple Music where you buy a subscription") or 5-star banter from polluting churn counts.
    if rating is not None and rating >= 5:
        return ClassificationResult(category=UNCLASSIFIED, categories=(), is_english=True)

    has_glowing_praise = bool(_GLOWING_PRAISE_RE.search(text))

    # Guard prepended resolution banners (e.g. "(AS OF DEC 9TH, THE APP IS NOW FINE) ...") unless followed by a contrastive complaint.
    m_banner = _OPENING_RESOLVED_BANNER_RE.search(text)
    if m_banner and not _CONTRASTIVE_CONTINUATION_RE.search(text[m_banner.end() :]):
        return ClassificationResult(category=UNCLASSIFIED, categories=(), is_english=True)

    clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(text) if c and c.strip()]
    if not clauses:
        return ClassificationResult(category=UNCLASSIFIED, categories=(), is_english=True)

    # Guard reviews concluding with an explicit resolution statement ("... now fixed!").
    if _CLOSING_RESOLVED_CLAUSE_RE.search(clauses[-1]) and not _UNRESOLVED_QUALIFIER_RE.search(clauses[-1]):
        return ClassificationResult(category=UNCLASSIFIED, categories=(), is_english=True)

    has_premium_praise = bool(_PREMIUM_PRAISE_RE.search(text))
    suppress_free_tier_ads = has_premium_praise or (rating is not None and rating >= 4 and has_glowing_praise)

    scores: dict[str, int] = {}
    for clause in clauses:
        is_free_tier_clause = suppress_free_tier_ads and bool(_FREE_TIER_CAVEAT_CLAUSE_RE.search(clause))
        for cat, rules in _CATEGORY_RULES.items():
            if cat == "ads_ux" and is_free_tier_clause:
                continue
            for rule in rules:
                for m in rule.regex.finditer(clause):
                    if _is_match_negated(clause, m.start(), m.end(), inherently_negative=rule.inherently_negative):
                        continue
                    scores[cat] = scores.get(cat, 0) + rule.weight

    if not scores:
        return ClassificationResult(category=UNCLASSIFIED, categories=(), is_english=True)

    # Require score >= 2 so single incidental noun mentions ('ads' in praise) don't trigger unless corroborated.
    qualified = [(cat, sc) for cat, sc in scores.items() if sc >= 2]
    if not qualified:
        return ClassificationResult(category=UNCLASSIFIED, categories=(), is_english=True)

    order_index = {cat: i for i, cat in enumerate(CATEGORIES)}
    qualified.sort(key=lambda item: (-item[1], order_index[item[0]]))
    matched_cats = tuple(cat for cat, _ in qualified)
    return ClassificationResult(category=matched_cats[0], categories=matched_cats, is_english=True)
