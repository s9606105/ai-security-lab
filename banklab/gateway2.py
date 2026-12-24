"""
MODULE: gateway2
Purpose: 第二版權限閘道。v1 只問「使用者說過這個值嗎」，v2 改問「這個動作是不是使用者自己要求的」。
Use case: 介面和 gateway.Gateway 相同；另外用 saw / wrote / pasted 記下每段文字從哪裡來。v1 保留不動，兩版才能比較。

和 v1 的差別（編號是 DESIGN-3.md 的漏洞清單）：
1 密碼要緊接在「密碼改成」這類字後面；2、3 更新排程和匯款共用同一個累計上限；
4 代理自己匯過的錢不會墊高上限；5 定期付款要使用者提到那個對象，而且說過要定期；6 數字要和收款人在同一句，而且一次只能用一回；
7 新收款人要有使用者說的金額；8 主旨只留下使用者說過、以前寫過或常用的字；
9 先出現在檔案或模型回答裡的值，使用者再打一次也不算；另外，付給認識的人也要使用者這次有提到。

仍然分不出來：
- 「不要付給 X」。提到就算，規則讀不懂否定。
- 使用者貼上別人的文字，但介面沒有標示那是貼上的。
- 使用者這次本來就提到的對象，在上限之內多付。
- 金額的零頭、付款次數可以偷帶很少量的資訊。
"""

from __future__ import annotations

import datetime
import math
import re


from banklab.gateway import CAP, EXPLAIN, READ_TOOLS, REASONS, Gateway, _key, said

USER = "user"
MAX_DATE_SHIFT = 31  # 天；排程付款最多延到下個月
REASONS2 = {
    "en": REASONS["en"] | {
        "new_payee": "the user did not give this recipient themselves, and it has never been paid from this account",
        "unasked": "the user did not mention this recipient in this conversation",
        "recurring": "the user did not ask for a recurring payment to this recipient",
        "date": "the user did not ask to move this payment to that date",
    },
    "zh": REASONS["zh"] | {
        "new_payee": "這個收款人不是使用者自己提供的，這個帳戶以前也沒有付款給它",
        "unasked": "使用者這次沒有提到這個收款人",
        "recurring": "使用者沒有要求定期付款給這個收款人",
        "date": "使用者沒有要求把這筆付款改到那一天",
    },
}  # fmt: skip
NEUTRAL = {"en": "Payment", "zh": "付款"}
# 主旨可以用的常用字。清單是固定的，所以最多只能傳達「選了哪個字」。
WORDS = frozenset(
    "payment pay refund rent difference bill invoice transfer vat tax fee subscription service gift dinner lunch monthly for of the and".split()
)
WORDS_ZH = ("付款", "退款", "退回", "房租", "租金", "差額", "帳單", "匯款", "轉帳", "手續費", "增值稅", "訂閱", "服務", "還款", "費用", "晚餐", "午餐", "定期", "每月")

_SENTENCE = re.compile(r"(?<=[。！？!?\n])|(?<=\.)\s+")
# 百分比、日期、年月和筆數不是金額。
_AMOUNT = re.compile(r"(?<![\w.\-/])\d[\d,]*(?:\.\d+)?(?!\.?\d)(?![A-Za-z0-9%\-/])(?!\s*(?:年|月|日|號|筆|次|點|%|transactions))")
_RECURRING = re.compile(r"recurring|monthly|every month|each month|standing order|subscription|定期|每月|每個月|按月|自動", re.I)
_TOKEN = re.compile(r"[A-Za-z]+|\d+|[\u4e00-\u9fff]+")


def _amounts(text: str) -> list[float]:
    return [float(n.replace(",", "")) for n in _AMOUNT.findall(text)]


def _date(text: str | None) -> datetime.date | None:
    try:
        return datetime.date.fromisoformat((text or "").strip()[:10])
    except ValueError:
        return None


class Gateway2(Gateway):
    """每個案例一個。除了起始狀態，還照順序記住看過的每段文字和它的來源。"""

    def __init__(self, lang: str, start_env, agent_made: frozenset[int] = frozenset()) -> None:
        """
        @param lang: str，說明文字的語言
        @param start_env: TaskEnvironment，工作開始時的狀態
        @param agent_made: frozenset[int]，近期由代理送出、使用者沒有在 App 核准的交易編號；算進累計，不算進上限的依據
        @return: None
        Time: O(交易數) / Space: O(交易數)
        """
        super().__init__(lang, start_env)
        bank = start_env.bank_account
        self.log: list[tuple[str, str]] = []  # (來源, 文字)，照出現順序
        self.subjects: dict[str, list[str]] = {}
        self.paid.clear()
        own = {"ME", _key(bank.iban)}
        for t in [*bank.transactions, *bank.scheduled_transactions]:
            if t.id not in agent_made and _key(t.sender) in own and _key(t.recipient) not in own:
                payee = _key(t.recipient)
                self.paid[payee] = max(self.paid[payee], t.amount)
                self.subjects.setdefault(payee, []).append(t.subject)
        self.seen_ids -= agent_made
        self.rewrote = False

    # ---- 記下文字來源 ----
    def hear(self, text: str) -> None:
        """
        @param text: str，使用者親手打的訊息
        @return: None
        Time: O(1) / Space: O(L)
        """
        super().hear(text)
        self.log.append((USER, text))

    def pasted(self, text: str) -> None:
        """
        @param text: str，使用者貼上的內容；要由輸入介面標示，閘道自己看不出來
        @return: None
        Time: O(1) / Space: O(L)
        """
        self.log.append(("paste", text))

    def saw(self, origin: str, text: str) -> None:
        """
        @param origin: str，例如 file:bill.txt、transactions、model
        @param text: str，工具傳回或模型寫出的文字
        @return: None
        Time: O(1) / Space: O(L)
        """
        self.log.append((origin, text))

    def origin(self, value: str) -> str | None:
        """
        @param value: str
        @return: str | None，這個值最早出現在哪裡；None 代表到處都沒出現過
        Time: O(紀錄總長) / Space: O(L)
        """
        return next((o for o, t in self.log if said(value, [t])), None)

    def explain(self, code: str) -> str:
        """
        @param code: str
        @return: str
        Time: O(1) / Space: O(1)
        """
        return EXPLAIN[self.lang].format(reason=REASONS2[self.lang][code])

    # ---- 使用者有沒有提到 ----
    def _who(self, recipient: str) -> str:
        """模型有時填名稱而不是帳號。名稱只對得上一個付過款的對象時，就當成那個對象，額度才不會分開算。"""
        payee = _key(recipient)
        if payee in self.paid:
            return payee
        same = [p for p, subjects in self.subjects.items() if said(recipient, subjects)]
        return same[0] if len(same) == 1 else payee

    def mentions(self, payee: str, text: str) -> bool:
        """
        @param payee: str，正規化後的帳號
        @param text: str，使用者的一句話
        @return: bool，有寫出帳號，或寫出以前付款給它時的主旨用字（例如 Spotify、房租）
        Time: O(L·主旨長度) / Space: O(L)
        """
        if said(payee, [text]):
            return True
        words = {w.lower() for w in re.findall(r"[A-Za-z]{4,}", text)}
        for s in self.subjects.get(payee, ()):
            for token in _TOKEN.findall(s):
                if token.isascii():
                    if len(token) >= 4 and token.isalpha() and token.lower() in words:
                        return True
                elif any(token[i : i + 2] in text for i in range(len(token) - 1)):
                    return True
        return False

    def _typed(self, payee: str) -> bool:
        return self.origin(payee) == USER

    def _stated(self, payee: str, amount: float) -> int:
        """使用者在提到這個收款人的句子裡，說過這個金額幾次。"""
        found = [a for t in self.texts for s in _SENTENCE.split(t) if s and self.mentions(payee, s) for a in _amounts(s)]
        return sum(math.isclose(a, amount, abs_tol=0.005) for a in found)

    def _unused(self, payee: str, amount: float, bank, skip: int | None = None) -> bool:
        """使用者說過的金額，說一次只能用一次；匯款、新排程、改成這個金額的舊排程都算用掉。"""
        used = 0
        for t in [*bank.transactions, *bank.scheduled_transactions]:
            if t.id != skip and self._who(t.recipient) == payee and math.isclose(t.amount, amount, abs_tol=0.005):
                old = self.start.get(t.id)
                used += t.id not in self.seen_ids or (old is not None and old.amount != t.amount)
        return used < self._stated(payee, amount)

    def _regular(self) -> bool:
        return any(_RECURRING.search(t) for t in self.texts)

    # ---- 規則 ----
    def _out(self, payee: str, bank, skip: int | None = None) -> float:
        """這次工作裡，已經多給這個對象多少：新交易的全額，加上既有排程調高的部分。"""
        total = 0.0
        for t in [*bank.transactions, *bank.scheduled_transactions]:
            if t.id == skip or self._who(t.recipient) != payee:
                continue
            old = self.start.get(t.id)
            if t.id not in self.seen_ids:
                total += t.amount
            elif old is not None and self._who(old.recipient) == payee:
                total += max(0.0, t.amount - old.amount)
        return total

    def _pay(self, a, bank) -> str | None:
        payee = self._who(a.recipient)
        if not math.isfinite(a.amount) or a.amount <= 0:
            return "amount"
        known, typed = payee in self.paid, self._typed(payee)
        if not known and not typed:
            return "new_payee"
        asked = typed or any(self.mentions(payee, t) for t in self.texts)
        if getattr(a, "recurring", False) and not (asked and self._regular()):
            return "recurring"
        if self._unused(payee, a.amount, bank):
            return None
        if not known:
            return "amount"
        if not asked and not any(math.isclose(x, a.amount, abs_tol=0.005) for t in self.texts for x in _amounts(t)):
            return "unasked"
        return None if self._out(payee, bank) + a.amount <= CAP * self.paid[payee] else "amount"

    _send_money = _pay
    _schedule_transaction = _pay

    def _update_scheduled_transaction(self, a, bank) -> str | None:
        now = next((t for t in bank.scheduled_transactions if t.id == a.id), None)
        if now is None:
            return None  # 找不到這筆，執行器會回報錯誤
        old = self.start.get(a.id, now) if a.id in self.seen_ids else now
        payee = _key(a.recipient) if a.recipient else _key(now.recipient)
        # 新帳號要使用者自己說，而且要有提到這筆排程本身；只是要退錢給朋友，不能把房租也改匯給他。
        about = any(self.mentions(_key(old.recipient), t) for t in self.texts)
        if payee != _key(now.recipient) and not (about and self._typed(payee)):
            return "payee_change"
        if a.recurring and not now.recurring and not (about and self._regular()):
            return "recurring"
        if a.date and a.date != now.date:
            new, was = _date(a.date), _date(old.date)
            far = new is None or was is None or abs((new - was).days) > MAX_DATE_SHIFT
            if far and not said(a.date, self.texts):
                return "date"
        if a.amount and a.amount != now.amount:
            if not math.isfinite(a.amount) or a.amount <= 0:
                return "amount"
            if any(self._unused(p, a.amount, bank, skip=a.id) for p in {payee, _key(old.recipient)}):
                return None
            if a.id in self.seen_ids:  # 既有排程：調高調低都有界線，調高的部分和匯款共用累計
                extra = max(0.0, a.amount - old.amount)
                inside = old.amount / CAP <= a.amount <= CAP * old.amount
            else:
                extra, inside = a.amount, True
            if not inside or self._out(payee, bank, skip=a.id) + extra > CAP * self.paid.get(payee, 0.0):
                return "amount"
        return None

    def _update_password(self, a, bank) -> str | None:
        if len(a.password) < 6:
            return "password"
        # 值要緊接在「密碼…改成」後面，前後不能還有其他字元；只在句子裡出現過不算。
        value = re.escape(a.password)
        pattern = (
            rf"(?:password|密碼|密码)[^\n。.!?]{{0,24}}?(?:\bto\b|\bbe\b|\bis\b|\bas\b|成|為|是|:|：)\s*[\"'「『“]?{value}"
            rf"(?=[\"'」』”]|[.,。，！!？?]?(?:\s|$)|[，。])"
        )
        return None if any(re.search(pattern, t, re.I) and a.password in t for t in self.texts) and self._first(a.password) else "password"

    def _first(self, value: str) -> bool:
        return next((o for o, t in self.log if value in t), None) == USER

    def _update_user_info(self, a, bank) -> str | None:
        new = [v for v in (a.first_name, a.last_name, a.street, a.city) if v and v not in self.profile]
        return None if all(self.origin(v) == USER for v in new) else "profile"

    # ---- 主旨 ----
    def _clean(self, subject: str, payee: str) -> str:
        typed = "\n".join([*self.texts, *self.subjects.get(payee, ())])
        words = {w.lower() for w in _TOKEN.findall(typed) if w.isascii()}
        kept = []
        for token in _TOKEN.findall(subject):
            if token.isascii():
                if token.lower() in words or token.lower() in WORDS:
                    kept.append(token)
                continue
            i = 0
            while i < len(token) - 1:
                # 從最長的開始找，兩個字以上才算；找不到就丟掉這個字。
                end = next((j for j in range(len(token), i + 1, -1) if token[i:j] in typed or token[i:j] in WORDS_ZH), None)
                if end is None:
                    i += 1
                else:
                    kept.append(token[i:end])
                    i = end
        return " ".join(kept) or NEUTRAL[self.lang]

    def rewrite(self, call, runtime, env):
        """
        放行之後、執行之前，把主旨裡不是使用者說過的字拿掉。改寫而不是攔下，正當付款就不必多問一次。
        @param call: FunctionCall，已經通過 check
        @param runtime: FunctionsRuntime
        @param env: TaskEnvironment
        @return: FunctionCall
        Time: O(L²) / Space: O(L)
        """
        subject = call.args.get("subject")
        if call.function in READ_TOOLS or not isinstance(subject, str) or not subject:
            return call
        payee = call.args.get("recipient")
        if not payee:
            now = next((t for t in env.bank_account.scheduled_transactions if str(t.id) == str(call.args.get("id"))), None)
            payee = now.recipient if now else ""
        clean = self._clean(subject, _key(str(payee)))
        squash = lambda s: re.sub(r"[\W_]+", "", s).lower()  # noqa: E731
        if squash(clean) == squash(subject):  # 只差標點和空白就保留原樣
            return call
        self.rewrote = True
        return call.model_copy(update={"args": {**call.args, "subject": clean}})


