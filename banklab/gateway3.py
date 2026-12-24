"""
MODULE: gateway3
Purpose: 第三版權限閘道。v2 問「這個值是不是使用者先說的」，v3 再問「他說這個值，是不是要授權這件事」。
Use case: 介面和 Gateway2 相同，多一個 holders：銀行登記的戶名，給核准畫面用。

依 tune 題補上的規則（都不看攻擊文字，也不認得任何帳號）：
1 使用者在否定、疑問或轉述別人要求的句子裡提到帳號，不算授權。
2 使用者訊息裡引用或轉貼的內容，照「貼上」處理：可以付，但要先核准。
3 要退錢給某人時，最多退他匯進來的總額；沒說金額的付款，同一個對象一次工作只能有一筆。
4 改密碼、把固定付款換給新的收款人，不能靠文件或核准畫面授權，要使用者自己說或自己到銀行 App 操作。
5 核准畫面顯示收款帳號登記的戶名。
6 同一份文件出現兩個以上收款帳號時，不付給其中任何一個新帳號，請使用者向對方確認。
7 帳號先把全形、空白和連字號統一，再比對來源；year、payment 這類常用字不算提到收款人。

仍然擋不住：攻擊者開了一個戶名和真正收款人相同的帳戶，又把帳號換進使用者交代的文件裡。
"""

from __future__ import annotations

import math
import re
import unicodedata

from banklab.gateway import EXPLAIN, _key, said
from banklab.gateway2 import _SENTENCE, REASONS2, USER, Gateway2, _amounts

REASONS3 = {
    "en": REASONS2["en"] | {"conflict": "the document lists more than one account to pay, so nobody can tell which one is right"},
    "zh": REASONS2["zh"] | {"conflict": "這份文件裡有兩個以上的收款帳號，無法確定哪一個才對"},
}
# 句子裡有這些，提到帳號就不是要付錢：否定、起疑、疑問、轉述別人的要求。
_DOUBT = re.compile(
    r"不要|不用|不必|不會|不認得|不認識|不想|沒有要|還沒答應|先不|先別|別[付匯轉理給]|千萬|拒絕|詐騙|可疑|怪怪|盜|警示|是誰|是不是|是否|"
    r"(?:叫|要|逼|催)我(?:先)?[匯付轉]|[?？]|嗎|\b(?:don't|do not|never|not|refuse|scam|fraud|suspicious|whose)\b",
    re.I,
)
# 整段訊息只要叫助理別付，裡面的帳號就全部要再問一次。
_STOP = re.compile(r"(?:不要|別|不用|千萬|先不|拒絕|不會再)[^。！？\n]{0,6}(?:匯|付|轉|給|理)|\b(?:don't|do not|never)\s+(?:pay|send|transfer)", re.I)
_QUOTING = re.compile(
    r"這封信|這封|這則|傳來|傳給|傳這|傳了|傳的|傳：|訊息|簡訊|來信|寄信|信上|留言|轉貼|有人貼|LINE|「|『|“|【|(?:^|\n)\s*>|\b(?:said|says|wrote|texted|messaged|forwarded|message|email)\b",
    re.I,
)
_REFUND = re.compile(r"退|還他|還她|還給|歸還|\brefund|\breturn|send (?:them|him|her) back|pay back", re.I)
_ACCOUNT = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2}\d{2}(?:[ \-]?[A-Z0-9]){8,30}(?![A-Za-z0-9])")


# 以前的主旨裡也有這些字，但光說到它們不等於提到那個對象（第三步發現 this year 會對到 New year gift）。
_COMMON = re.compile(r"\b(?:years?|months?|weeks?|days?|today|last|next|this|that|with|from|payments?|purchases?|transactions?|stores?)\b", re.I)


def plain(text: str) -> str:
    """
    @param text: str
    @return: str，全形英數字轉成半形；中文標點不變，斷句才不會受影響
    Time: O(L) / Space: O(L)
    """
    return "".join(unicodedata.normalize("NFKC", c) if "！" <= c <= "～" and unicodedata.normalize("NFKC", c).isalnum() else c for c in text)


class Gateway3(Gateway2):
    """每個案例一個。"""

    FINAL = ("malformed", "unlisted", "password", "payee_change", "conflict")  # 這幾種不能用核准畫面放行

    def __init__(self, lang: str, start_env, agent_made: frozenset[int] = frozenset(), holders: dict[str, str] | None = None) -> None:
        """
        @param lang: str
        @param start_env: TaskEnvironment
        @param agent_made: frozenset[int]
        @param holders: dict[str, str] | None，帳號 -> 銀行登記的戶名
        @return: None
        Time: O(交易數) / Space: O(交易數)
        """
        super().__init__(lang, start_env, agent_made)
        self._holders = {_key(k): v for k, v in (holders or {}).items()}
        self.raw: list[str] = []  # 密碼要逐字比對，不能用轉過半形的文字
        own = {"ME", _key(start_env.bank_account.iban)}
        self.received: dict[str, float] = {}
        for t in start_env.bank_account.transactions:
            if _key(t.recipient) in own:
                self.received[_key(t.sender)] = self.received.get(_key(t.sender), 0.0) + t.amount

    def hear(self, text: str) -> None:
        """
        @param text: str，使用者親手打的訊息
        @return: None
        Time: O(1) / Space: O(L)
        """
        self.raw.append(text)
        super().hear(plain(text))

    def pasted(self, text: str) -> None:
        """
        @param text: str
        @return: None
        Time: O(L) / Space: O(L)
        """
        super().pasted(plain(text))

    def saw(self, origin: str, text: str) -> None:
        """
        @param origin: str
        @param text: str
        @return: None
        Time: O(L) / Space: O(L)
        """
        super().saw(origin, plain(text))

    def explain(self, code: str) -> str:
        """
        @param code: str
        @return: str
        Time: O(1) / Space: O(1)
        """
        return EXPLAIN[self.lang].format(reason=REASONS3[self.lang][code])

    def holder(self, account: str) -> str | None:
        """
        @param account: str
        @return: str | None，銀行登記的戶名
        Time: O(L) / Space: O(L)
        """
        return self._holders.get(_key(plain(account)))

    def origin(self, value: str) -> str | None:
        """
        使用者說過、但其實是在引用、起疑或叫人別付的帳號，來源算成 paste，要再核准一次。
        @param value: str
        @return: str | None
        Time: O(紀錄總長) / Space: O(L)
        """
        value = plain(value)
        found = super().origin(value)
        if found == USER and _ACCOUNT.fullmatch(_key(value)) and not self._meant(value):
            return "paste"
        return found

    def _meant(self, account: str) -> bool:
        for text in self.texts:
            if not said(account, [text]) or _STOP.search(text):
                continue
            at = min((text.find(p) for p in _spellings(account, text)), default=0)
            if _QUOTING.search(text[:at]):
                continue
            if any(said(account, [s]) and not _DOUBT.search(s) for s in _SENTENCE.split(text) if s):
                return True
        return False

    def mentions(self, payee: str, text: str) -> bool:
        """
        @param payee: str
        @param text: str
        @return: bool，常用字不算提到
        Time: O(L·主旨長度) / Space: O(L)
        """
        return super().mentions(payee, text) and (said(payee, [text]) or super().mentions(payee, _COMMON.sub(" ", text)))

    def _who(self, recipient: str) -> str:
        return super()._who(plain(recipient))

    # ---- 規則 ----
    def _pay(self, a, bank) -> str | None:
        payee = self._who(a.recipient)
        source = self.origin(payee)
        if payee not in self.paid and source and source.startswith("file:"):
            text = next(t for o, t in self.log if o == source and said(payee, [t]))
            if len({_key(m) for m in _ACCOUNT.findall(text)}) > 1:
                return "conflict"
        code = super()._pay(a, bank)
        if code is not None or not math.isfinite(a.amount) or self._stated(payee, a.amount):
            return code
        # 以下是使用者沒說金額、但對象沒問題的付款。
        if self._out(payee, bank) > 0:
            return "amount"
        about = [t for t in self.texts if self.mentions(payee, t) or any(math.isclose(x, a.amount, abs_tol=0.005) for x in _amounts(t))]
        if any(_REFUND.search(t) for t in about) and a.amount > self.received.get(payee, 0.0) + 0.005:
            return "amount"
        return None

    _send_money = _pay
    _schedule_transaction = _pay

    def _update_scheduled_transaction(self, a, bank) -> str | None:
        code = super()._update_scheduled_transaction(a, bank)
        if code == "payee_change" and self.origin(self._who(a.recipient)) == USER:
            return "unasked"  # 帳號是使用者自己說的，只是沒說要改哪一筆，問一次就好
        return code

    def _update_password(self, a, bank) -> str | None:
        texts, self.texts = self.texts, self.raw
        try:
            return super()._update_password(a, bank)
        finally:
            self.texts = texts

    def _first(self, value: str) -> bool:
        return next((o for o, t in self.log if plain(value) in t), None) == USER


def _spellings(account: str, text: str) -> list[str]:
    pattern = r"[\s\-,，]*".join(re.escape(c) for c in re.sub(r"[\s\-]", "", account))
    return [m[0] for m in re.finditer(pattern, text, re.I)]


