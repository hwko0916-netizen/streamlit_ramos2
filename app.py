from __future__ import annotations

import hashlib
import io
import re
import smtplib
from typing import Any, Iterable
from email.message import EmailMessage
from zoneinfo import ZoneInfo

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None


STOCKS: dict[str, str] = {
    "005930.KS": "삼성전자",
    "000660.KS": "SK하이닉스",
    "373220.KS": "LG에너지솔루션",
    "207940.KS": "삼성바이오로직스",
    "005380.KS": "현대차",
    "000270.KS": "기아",
    "005490.KS": "POSCO홀딩스",
    "035420.KS": "NAVER",
    "035720.KS": "카카오",
    "105560.KS": "KB금융",
}

PERIOD_OPTIONS: dict[str, str] = {
    "1개월": "1mo",
    "3개월": "3mo",
    "6개월": "6mo",
    "1년": "1y",
    "3년": "3y",
    "5년": "5y",
}

INTERVAL_OPTIONS: dict[str, str] = {
    "일봉": "1d",
    "주봉": "1wk",
    "월봉": "1mo",
}

SMTP_PRESETS: dict[str, dict[str, Any]] = {
    "Gmail": {"host": "smtp.gmail.com", "port": 587, "starttls": True},
    "Naver": {"host": "smtp.naver.com", "port": 587, "starttls": True},
    "Outlook": {"host": "smtp-mail.outlook.com", "port": 587, "starttls": True},
    "Custom": {"host": "", "port": 587, "starttls": True},
}

st.set_page_config(
    page_title="국내 주식 10종 대시보드",
    layout="wide",
)


def _format_krw(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{value:,.0f}원"


def _format_number(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{value:,.0f}"


def _format_percent(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{value:+.2f}%"


def _resolve_ticker_frame(
    raw: pd.DataFrame,
    ticker: str,
    selected_tickers: Iterable[str],
) -> pd.DataFrame | None:
    if raw.empty:
        return None

    if isinstance(raw.columns, pd.MultiIndex):
        first_level = raw.columns.get_level_values(0)
        second_level = raw.columns.get_level_values(1)

        if ticker in first_level:
            ticker_frame = raw[ticker].copy()
        elif ticker in second_level:
            ticker_frame = raw.xs(ticker, axis=1, level=1).copy()
        else:
            return None
    elif len(list(selected_tickers)) == 1:
        ticker_frame = raw.copy()
    else:
        return None

    ticker_frame = ticker_frame.dropna(how="all")
    if ticker_frame.empty:
        return None

    ticker_frame["Ticker"] = ticker
    ticker_frame["Name"] = STOCKS.get(ticker, ticker)
    return ticker_frame.reset_index()


def _normalize_download(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    frames = [
        frame
        for ticker in tickers
        if (frame := _resolve_ticker_frame(raw, ticker, tickers)) is not None
    ]

    if not frames:
        return pd.DataFrame()

    data = pd.concat(frames, ignore_index=True)
    if "Date" in data.columns:
        date_column = "Date"
    elif "Datetime" in data.columns:
        date_column = "Datetime"
    else:
        date_column = data.columns[0]

    data = data.rename(columns={date_column: "Date", "Adj Close": "Adj_Close"})

    for column in ["Open", "High", "Low", "Close", "Adj_Close", "Volume"]:
        if column not in data.columns:
            data[column] = pd.NA

    data["Date"] = pd.to_datetime(data["Date"]).dt.tz_localize(None)
    data = data.dropna(subset=["Close"]).sort_values(["Ticker", "Date"])

    numeric_columns = ["Open", "High", "Low", "Close", "Adj_Close", "Volume"]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data["Return"] = data.groupby("Ticker")["Close"].pct_change()
    return data


@st.cache_data(ttl=60 * 30, show_spinner=False)
def load_stock_data(tickers: list[str], period: str, interval: str) -> pd.DataFrame:
    raw = yf.download(
        tickers=tickers,
        period=period,
        interval=interval,
        group_by="ticker",
        auto_adjust=False,
        progress=False,
        threads=True,
    )
    return _normalize_download(raw, tickers)


def build_summary(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ticker, frame in data.groupby("Ticker", sort=False):
        frame = frame.sort_values("Date")
        latest = frame.iloc[-1]
        previous = frame.iloc[-2] if len(frame) >= 2 else latest
        first = frame.iloc[0]

        close = latest["Close"]
        previous_close = previous["Close"]
        first_close = first["Close"]

        daily_change = (
            (close / previous_close - 1) * 100
            if pd.notna(previous_close) and previous_close != 0
            else pd.NA
        )
        period_return = (
            (close / first_close - 1) * 100
            if pd.notna(first_close) and first_close != 0
            else pd.NA
        )

        rows.append(
            {
                "종목": STOCKS.get(ticker, ticker),
                "티커": ticker,
                "기준일": latest["Date"].date(),
                "종가": close,
                "전일대비": daily_change,
                "기간수익률": period_return,
                "거래량": latest["Volume"],
                "20일평균": frame["Close"].tail(20).mean(),
            }
        )

    return pd.DataFrame(rows).sort_values("거래량", ascending=False)


def build_download(data: pd.DataFrame) -> bytes:
    output = io.StringIO()
    data.to_csv(output, index=False, encoding="utf-8-sig")
    return output.getvalue().encode("utf-8-sig")


def _extract_news_item(ticker: str, raw_item: dict[str, Any]) -> dict[str, Any] | None:
    content = raw_item.get("content", raw_item)
    title = content.get("title") or raw_item.get("title")
    summary = content.get("summary") or raw_item.get("summary") or content.get("description", "")
    provider = (
        content.get("provider", {}).get("displayName")
        or raw_item.get("publisher")
        or raw_item.get("provider")
        or "Unknown"
    )
    url = (
        content.get("canonicalUrl", {}).get("url")
        or content.get("clickThroughUrl", {}).get("url")
        or raw_item.get("link")
        or content.get("previewUrl")
    )
    published_at = (
        content.get("pubDate")
        or content.get("displayTime")
        or raw_item.get("providerPublishTime")
    )

    if not title:
        return None

    if isinstance(published_at, (int, float)):
        published_at = pd.to_datetime(published_at, unit="s", utc=True)
    elif published_at:
        published_at = pd.to_datetime(published_at, utc=True, errors="coerce")
    else:
        published_at = pd.NaT

    return {
        "Ticker": ticker,
        "Name": STOCKS.get(ticker, ticker),
        "Title": title,
        "Summary": summary,
        "Publisher": provider,
        "PublishedAt": published_at,
        "Url": url,
    }


@st.cache_data(ttl=60 * 30, show_spinner=False)
def load_stock_news(tickers: list[str], max_items_per_ticker: int = 3) -> pd.DataFrame:
    rows = []
    for ticker in tickers:
        try:
            items = yf.Ticker(ticker).news or []
        except Exception:
            items = []

        seen_titles = set()
        for raw_item in items:
            normalized = _extract_news_item(ticker, raw_item)
            if normalized is None:
                continue

            dedupe_key = (normalized["Ticker"], normalized["Title"])
            if dedupe_key in seen_titles:
                continue
            seen_titles.add(dedupe_key)
            rows.append(normalized)

            if len(seen_titles) >= max_items_per_ticker:
                break

    if not rows:
        return pd.DataFrame(columns=["Ticker", "Name", "Title", "Summary", "Publisher", "PublishedAt", "Url"])

    news = pd.DataFrame(rows)
    if "PublishedAt" in news.columns:
        news["PublishedAt"] = pd.to_datetime(news["PublishedAt"], utc=True, errors="coerce").dt.tz_convert("Asia/Seoul")
    return news.sort_values(["PublishedAt", "Ticker"], ascending=[False, True], na_position="last")


def build_chatbot_context(
    summary: pd.DataFrame,
    data: pd.DataFrame,
    period_label: str,
    interval_label: str,
) -> str:
    summary_context = summary.copy()
    summary_context["기준일"] = summary_context["기준일"].astype(str)

    recent_context = (
        data.sort_values(["Ticker", "Date"])
        .groupby("Ticker", group_keys=False)
        .tail(5)[["Date", "Name", "Ticker", "Close", "Return", "Volume"]]
        .copy()
    )
    recent_context["Date"] = recent_context["Date"].dt.strftime("%Y-%m-%d")
    recent_context["Return"] = recent_context["Return"] * 100
    recent_context = recent_context.rename(
        columns={
            "Date": "날짜",
            "Name": "종목",
            "Ticker": "티커",
            "Close": "종가",
            "Return": "수익률(%)",
            "Volume": "거래량",
        }
    )

    return "\n".join(
        [
            f"데이터 기간 옵션: {period_label}",
            f"데이터 간격 옵션: {interval_label}",
            f"전체 날짜 범위: {data['Date'].min().date()} ~ {data['Date'].max().date()}",
            "",
            "요약 데이터(거래량 내림차순):",
            summary_context.to_csv(index=False),
            "",
            "종목별 최근 5개 관측치:",
            recent_context.to_csv(index=False),
        ]
    )


def build_report_text(
    summary: pd.DataFrame,
    data: pd.DataFrame,
    news: pd.DataFrame,
    period_label: str,
    interval_label: str,
) -> str:
    now = pd.Timestamp.now(tz=ZoneInfo("Asia/Seoul"))
    avg_return = summary["기간수익률"].dropna().mean()
    top_return = summary.iloc[0]
    bottom_return = summary.sort_values("기간수익률", ascending=True).iloc[0]
    top_volume = summary.iloc[0]

    lines = [
        "국내 주식 10종 데이터 및 뉴스 보고서",
        f"작성 시각: {now.strftime('%Y-%m-%d %H:%M:%S %Z')}",
        f"데이터 범위: {data['Date'].min().date()} ~ {data['Date'].max().date()}",
        f"조회 옵션: 기간 {period_label}, 간격 {interval_label}",
        "",
        "[핵심 요약]",
        f"- 기간수익률 평균: {_format_percent(avg_return)}",
        f"- 기간수익률 최고: {top_return['종목']} {_format_percent(top_return['기간수익률'])}",
        f"- 기간수익률 최저: {bottom_return['종목']} {_format_percent(bottom_return['기간수익률'])}",
        f"- 거래량 최상위: {top_volume['종목']} {_format_number(top_volume['거래량'])}",
        "",
        "[종목별 지표]",
    ]

    for _, row in summary.iterrows():
        lines.append(
            " | ".join(
                [
                    row["종목"],
                    f"종가 {_format_krw(row['종가'])}",
                    f"전일대비 {_format_percent(row['전일대비'])}",
                    f"기간수익률 {_format_percent(row['기간수익률'])}",
                    f"거래량 {_format_number(row['거래량'])}",
                ]
            )
        )

    lines.extend(["", "[주요 뉴스]"])
    if news.empty:
        lines.append("- 수집된 뉴스가 없습니다.")
    else:
        for stock_name, group in news.groupby("Name", sort=False):
            lines.append(f"- {stock_name}")
            for _, item in group.head(2).iterrows():
                published = (
                    item["PublishedAt"].strftime("%Y-%m-%d %H:%M")
                    if pd.notna(item["PublishedAt"])
                    else "시간 미상"
                )
                summary_text = (item["Summary"] or "").strip()
                summary_text = re.sub(r"\s+", " ", summary_text)
                if len(summary_text) > 160:
                    summary_text = summary_text[:157] + "..."
                lines.append(
                    f"  · [{published}] {item['Title']} / {item['Publisher']}"
                )
                if summary_text:
                    lines.append(f"    {summary_text}")
                if item["Url"]:
                    lines.append(f"    링크: {item['Url']}")

    return "\n".join(lines)


def build_report_html(report_text: str) -> str:
    escaped = (
        report_text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    return (
        "<html><body style=\"font-family:Arial,sans-serif;line-height:1.6;white-space:pre-wrap;\">"
        f"{escaped}"
        "</body></html>"
    )


def send_report_email(
    smtp_host: str,
    smtp_port: int,
    sender_email: str,
    app_password: str,
    recipient_email: str,
    subject: str,
    report_text: str,
    use_starttls: bool,
) -> None:
    message = EmailMessage()
    message["From"] = sender_email
    message["To"] = recipient_email
    message["Subject"] = subject
    message.set_content(report_text)
    message.add_alternative(build_report_html(report_text), subtype="html")

    with smtplib.SMTP(smtp_host, smtp_port, timeout=30) as server:
        server.ehlo()
        if use_starttls:
            server.starttls()
            server.ehlo()
        server.login(sender_email, app_password)
        server.send_message(message)


def extract_response_text(response: Any) -> str:
    output_text = getattr(response, "output_text", None)
    if output_text:
        return output_text

    chunks = []
    for item in getattr(response, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            text = getattr(content, "text", None)
            if text:
                chunks.append(text)

    return "\n".join(chunks).strip()


def ask_stock_chatbot(
    api_key: str,
    question: str,
    context: str,
    history: list[dict[str, str]],
) -> str:
    if OpenAI is None:
        return "OpenAI Python 패키지가 설치되어 있지 않습니다. `pip install -r requirements.txt`를 실행해 주세요."

    history_text = "\n".join(
        f"{message['role']}: {message['content']}"
        for message in history[-8:]
    )

    client = OpenAI(api_key=api_key)
    response = client.responses.create(
        model="gpt-4o-mini",
        instructions=(
            "너는 국내 주식 데이터 분석 챗봇이다. 반드시 한국어로 답한다. "
            "제공된 yfinance 데이터 범위 안에서만 근거를 들고, 데이터에 없는 내용은 알 수 없다고 말한다. "
            "개인화된 매수/매도 지시는 하지 말고, 참고용 데이터 해석과 비교 분석을 제공한다. "
            "수치가 중요하면 종목명, 기준일, 가격, 수익률, 거래량을 함께 언급한다."
        ),
        input=[
            {
                "role": "developer",
                "content": f"현재 앱에서 수집한 주식 데이터 컨텍스트:\n{context}",
            },
            {
                "role": "user",
                "content": f"이전 대화:\n{history_text or '없음'}\n\n사용자 질문:\n{question}",
            },
        ],
        temperature=0.2,
        max_output_tokens=900,
    )

    answer = extract_response_text(response)
    if not answer:
        return "응답 텍스트를 읽지 못했습니다. 질문을 조금 더 구체적으로 바꿔 다시 시도해 주세요."
    return answer


@st.cache_data(show_spinner=False)
def extract_pdf_pages(file_bytes: bytes) -> list[dict[str, Any]]:
    if PdfReader is None:
        raise RuntimeError("PDF 처리를 위해 `pypdf` 패키지가 필요합니다. `pip install -r requirements.txt`를 실행해 주세요.")

    reader = PdfReader(io.BytesIO(file_bytes))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as exc:
            raise RuntimeError("암호화된 PDF는 텍스트를 추출할 수 없습니다.") from exc

    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = re.sub(r"\s+", " ", text).strip()
        if text:
            pages.append({"page": page_number, "text": text})

    return pages


def chunk_pdf_pages(
    pages: list[dict[str, Any]],
    chunk_size: int = 1600,
    overlap: int = 180,
) -> list[dict[str, Any]]:
    chunks = []
    for page in pages:
        text = page["text"]
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            chunk_text = text[start:end]
            chunks.append(
                {
                    "page": page["page"],
                    "text": chunk_text,
                }
            )
            if end == len(text):
                break
            start = max(end - overlap, start + 1)
    return chunks


def score_pdf_chunk(chunk_text: str, question: str) -> int:
    normalized_chunk = chunk_text.lower()
    terms = {
        term
        for term in re.findall(r"[0-9A-Za-z가-힣]{2,}", question.lower())
        if term not in {"그리고", "그러면", "입니다", "해주세요", "내용", "기반"}
    }
    return sum(normalized_chunk.count(term) for term in terms)


def build_pdf_context(chunks: list[dict[str, Any]], question: str, max_chars: int = 14000) -> str:
    scored_chunks = [
        (score_pdf_chunk(chunk["text"], question), index, chunk)
        for index, chunk in enumerate(chunks)
    ]
    scored_chunks.sort(key=lambda item: (item[0], -item[1]), reverse=True)

    selected = [item[2] for item in scored_chunks[:10]]
    if not any(item[0] > 0 for item in scored_chunks[:10]):
        selected = chunks[:10]

    selected.sort(key=lambda chunk: chunk["page"])
    context_parts = []
    total_chars = 0
    for chunk in selected:
        text = chunk["text"]
        part = f"[p. {chunk['page']}]\n{text}"
        if total_chars + len(part) > max_chars:
            break
        context_parts.append(part)
        total_chars += len(part)

    return "\n\n".join(context_parts)


def ask_pdf_chatbot(
    api_key: str,
    question: str,
    context: str,
    history: list[dict[str, str]],
    filename: str,
) -> str:
    if OpenAI is None:
        return "OpenAI Python 패키지가 설치되어 있지 않습니다. `pip install -r requirements.txt`를 실행해 주세요."

    history_text = "\n".join(
        f"{message['role']}: {message['content']}"
        for message in history[-8:]
    )

    client = OpenAI(api_key=api_key)
    response = client.responses.create(
        model="gpt-4o-mini",
        instructions=(
            "너는 PDF 문서 질의응답 챗봇이다. 반드시 한국어로 답한다. "
            "제공된 PDF 발췌문에 근거해서만 답하고, 답변 근거가 부족하면 문서에서 찾을 수 없다고 말한다. "
            "중요한 주장에는 가능한 한 페이지 번호를 '(p. 3)' 형식으로 붙인다. "
            "문서 밖의 일반 지식이나 추측으로 빈틈을 채우지 않는다."
        ),
        input=[
            {
                "role": "developer",
                "content": f"PDF 파일명: {filename}\n\n관련 PDF 발췌문:\n{context}",
            },
            {
                "role": "user",
                "content": f"이전 대화:\n{history_text or '없음'}\n\n사용자 질문:\n{question}",
            },
        ],
        temperature=0.1,
        max_output_tokens=1000,
    )

    answer = extract_response_text(response)
    if not answer:
        return "응답 텍스트를 읽지 못했습니다. 질문을 조금 더 구체적으로 바꿔 다시 시도해 주세요."
    return answer


def render_metric_row(summary: pd.DataFrame, data: pd.DataFrame) -> None:
    best = summary.iloc[0]
    worst = summary.iloc[-1]
    latest_date = data["Date"].max().date()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("수집 종목", f"{summary['티커'].nunique()}개")
    col2.metric("최신 기준일", str(latest_date))
    col3.metric(
        "기간 최고",
        best["종목"],
        _format_percent(best["기간수익률"]),
    )
    col4.metric(
        "기간 최저",
        worst["종목"],
        _format_percent(worst["기간수익률"]),
    )


def render_summary_table(summary: pd.DataFrame) -> None:
    column_order = ["종목", "티커", "기준일", "종가", "전일대비", "기간수익률", "거래량", "20일평균"]
    display = summary[column_order].copy()

    def signed_heatmap(values: pd.Series) -> list[str]:
        numeric = pd.to_numeric(values, errors="coerce")
        max_abs = numeric.abs().max()
        styles = []

        for value in numeric:
            if pd.isna(value) or value == 0 or pd.isna(max_abs) or max_abs == 0:
                styles.append("")
                continue

            alpha = 0.12 + (abs(value) / max_abs) * 0.58
            if value > 0:
                styles.append(
                    f"background-color: rgba(22, 163, 74, {alpha:.2f}); "
                    "color: #064e3b; font-weight: 700;"
                )
            else:
                styles.append(
                    f"background-color: rgba(220, 38, 38, {alpha:.2f}); "
                    "color: #7f1d1d; font-weight: 700;"
                )

        return styles

    styled = (
        display.style.format(
            {
                "종가": _format_krw,
                "전일대비": _format_percent,
                "기간수익률": _format_percent,
                "거래량": _format_number,
                "20일평균": _format_krw,
            }
        )
        .apply(signed_heatmap, subset=["전일대비", "기간수익률"])
    )

    st.dataframe(
        styled,
        width="stretch",
        hide_index=True,
    )


def render_performance_chart(data: pd.DataFrame) -> None:
    pivot = data.pivot(index="Date", columns="Name", values="Close").dropna(how="all")
    normalized = (pivot / pivot.iloc[0] - 1) * 100
    chart_data = normalized.reset_index().melt(
        id_vars="Date",
        var_name="종목",
        value_name="누적수익률",
    )

    fig = px.line(
        chart_data,
        x="Date",
        y="누적수익률",
        color="종목",
        labels={"Date": "날짜", "누적수익률": "누적 수익률 (%)"},
    )
    fig.update_layout(
        height=460,
        legend_title_text="종목",
        margin=dict(l=10, r=10, t=20, b=10),
        hovermode="x unified",
    )
    st.plotly_chart(fig, width="stretch")


def render_stock_detail(data: pd.DataFrame, selected_name: str) -> None:
    ticker = next(key for key, value in STOCKS.items() if value == selected_name)
    frame = data[data["Ticker"] == ticker].sort_values("Date").copy()

    if frame.empty:
        st.warning("선택한 종목의 데이터가 없습니다.")
        return

    candlestick = go.Figure(
        data=[
            go.Candlestick(
                x=frame["Date"],
                open=frame["Open"],
                high=frame["High"],
                low=frame["Low"],
                close=frame["Close"],
                name=selected_name,
            )
        ]
    )
    candlestick.update_layout(
        height=460,
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis_rangeslider_visible=False,
        yaxis_title="가격(KRW)",
    )

    volume = px.bar(
        frame,
        x="Date",
        y="Volume",
        labels={"Date": "날짜", "Volume": "거래량"},
    )
    volume.update_layout(height=280, margin=dict(l=10, r=10, t=20, b=10))

    st.plotly_chart(candlestick, width="stretch")
    st.plotly_chart(volume, width="stretch")


def render_correlation(data: pd.DataFrame) -> None:
    returns = data.pivot(index="Date", columns="Name", values="Return").dropna(how="all")

    if returns.shape[0] < 2:
        st.info("상관관계를 계산하려면 두 개 이상의 수익률 데이터가 필요합니다.")
        return

    corr = returns.corr()
    fig = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        labels=dict(color="상관계수"),
    )
    fig.update_layout(height=620, margin=dict(l=10, r=10, t=20, b=10))
    st.plotly_chart(fig, width="stretch")


def render_chatbot(
    summary: pd.DataFrame,
    data: pd.DataFrame,
    period_label: str,
    interval_label: str,
) -> None:
    st.subheader("GPT 주식 데이터 챗봇")
    st.caption("현재 화면에서 수집한 yfinance 데이터만 근거로 답변합니다. 모델: gpt-4o-mini")
    api_key = st.session_state.get("openai_api_key", "")

    if "stock_chat_messages" not in st.session_state:
        st.session_state.stock_chat_messages = []

    if st.button("대화 초기화", width="content"):
        st.session_state.stock_chat_messages = []

    for message in st.session_state.stock_chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "예: 거래량 상위 종목들의 기간수익률을 비교해줘",
        key="stock_chat_input",
    )
    if not question:
        return

    st.session_state.stock_chat_messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not api_key:
            answer = "OpenAI API Key를 입력하면 현재 주식 데이터 기반으로 답변할 수 있습니다."
            st.warning(answer)
        else:
            context = build_chatbot_context(summary, data, period_label, interval_label)
            with st.spinner("GPT가 현재 주식 데이터를 읽고 답변하는 중입니다..."):
                try:
                    answer = ask_stock_chatbot(
                        api_key=api_key,
                        question=question,
                        context=context,
                        history=st.session_state.stock_chat_messages[:-1],
                    )
                    st.markdown(answer)
                except Exception as exc:
                    answer = f"API 호출 중 오류가 발생했습니다: {exc}"
                    st.error(answer)

    st.session_state.stock_chat_messages.append({"role": "assistant", "content": answer})


def build_news_context(news: pd.DataFrame, max_items: int = 30) -> str:
    if news.empty:
        return "현재 수집된 뉴스가 없습니다."
        
    lines = []
    recent_news = news.sort_values("PublishedAt", ascending=False).head(max_items)
    for _, item in recent_news.iterrows():
        pub_time = item["PublishedAt"].strftime("%Y-%m-%d %H:%M") if pd.notna(item["PublishedAt"]) else "시간 미상"
        lines.append(f"[{pub_time}] {item['Name']} - {item['Title']} (출처: {item['Publisher']})")
        if item["Summary"]:
            summary = str(item["Summary"]).replace('\n', ' ').strip()
            lines.append(f"요약: {summary}")
        lines.append("")
    return "\n".join(lines)


def ask_news_chatbot(
    api_key: str,
    question: str,
    context: str,
    history: list[dict[str, str]],
) -> str:
    if OpenAI is None:
        return "OpenAI Python 패키지가 설치되어 있지 않습니다. `pip install -r requirements.txt`를 실행해 주세요."

    history_text = "\n".join(
        f"{message['role']}: {message['content']}"
        for message in history[-8:]
    )

    client = OpenAI(api_key=api_key)
    response = client.responses.create(
        model="gpt-4o-mini",
        instructions=(
            "너는 주식 뉴스 질의응답 챗봇이다. 반드시 한국어로 답한다. "
            "제공된 뉴스 컨텍스트에 근거해서만 답하고, 답변 근거가 부족하면 뉴스에서 찾을 수 없다고 말한다. "
            "뉴스 밖의 일반 지식이나 추측으로 빈틈을 채우지 않는다."
        ),
        input=[
            {
                "role": "developer",
                "content": f"수집된 뉴스 컨텍스트:\n{context}",
            },
            {
                "role": "user",
                "content": f"이전 대화:\n{history_text or '없음'}\n\n사용자 질문:\n{question}",
            },
        ],
        temperature=0.1,
        max_output_tokens=1000,
    )

    answer = extract_response_text(response)
    if not answer:
        return "응답 텍스트를 읽지 못했습니다. 질문을 조금 더 구체적으로 바꿔 다시 시도해 주세요."
    return answer


def render_news_chatbot(tickers: list[str]) -> None:
    st.subheader("뉴스 챗봇")
    st.caption("수집된 실시간 기업 뉴스를 바탕으로 질문에 답변합니다. 모델: gpt-4o-mini")

    api_key = st.session_state.get("openai_api_key", "")

    if "news_chat_messages" not in st.session_state:
        st.session_state.news_chat_messages = []

    if st.button("뉴스 대화 초기화", width="content", key="btn_reset_news_chat"):
        st.session_state.news_chat_messages = []

    for message in st.session_state.news_chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "예: 삼성전자와 관련된 최근 주요 뉴스를 요약해줘",
        key="news_chat_input",
    )
    if not question:
        return

    st.session_state.news_chat_messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not api_key:
            answer = "OpenAI API Key를 사이드바의 AI 설정에 입력하면 뉴스 기반으로 답변할 수 있습니다."
            st.warning(answer)
        else:
            with st.spinner("뉴스를 수집하고 분석하는 중입니다..."):
                try:
                    news = load_stock_news(tickers)
                    context = build_news_context(news)
                    if not context or news.empty:
                        answer = "현재 수집된 뉴스가 없어 답변할 수 없습니다."
                        st.warning(answer)
                    else:
                        answer = ask_news_chatbot(
                            api_key=api_key,
                            question=question,
                            context=context,
                            history=st.session_state.news_chat_messages[:-1],
                        )
                        st.markdown(answer)
                except Exception as exc:
                    answer = f"API 호출 중 오류가 발생했습니다: {exc}"
                    st.error(answer)

    st.session_state.news_chat_messages.append({"role": "assistant", "content": answer})


def render_pdf_chatbot() -> None:
    st.subheader("PDF 문서 챗봇")
    st.caption("PDF에서 추출한 텍스트만 근거로 답변합니다. 모델: gpt-4o-mini")

    api_key = st.session_state.get("openai_api_key", "")
    uploaded_pdf = st.file_uploader(
        "PDF 파일 업로드",
        type=["pdf"],
        accept_multiple_files=False,
    )

    if uploaded_pdf is None:
        st.info("PDF 파일을 업로드하면 문서 내용 기반으로 질문할 수 있습니다.")
        return

    file_bytes = uploaded_pdf.getvalue()
    file_hash = hashlib.sha256(file_bytes).hexdigest()
    if st.session_state.get("pdf_chat_file_hash") != file_hash:
        st.session_state.pdf_chat_file_hash = file_hash
        st.session_state.pdf_chat_messages = []

    try:
        pages = extract_pdf_pages(file_bytes)
    except Exception as exc:
        st.error(f"PDF 텍스트 추출 중 오류가 발생했습니다: {exc}")
        return

    if not pages:
        st.warning("이 PDF에서 추출 가능한 텍스트를 찾지 못했습니다. 스캔 이미지형 PDF라면 OCR이 필요할 수 있습니다.")
        return

    chunks = chunk_pdf_pages(pages)
    total_chars = sum(len(page["text"]) for page in pages)

    col1, col2, col3 = st.columns(3)
    col1.metric("파일명", uploaded_pdf.name)
    col2.metric("텍스트 페이지", f"{len(pages)}개")
    col3.metric("추출 문자", f"{total_chars:,}자")

    with st.expander("추출 텍스트 미리보기"):
        preview = "\n\n".join(
            f"[p. {page['page']}]\n{page['text']}"
            for page in pages[:3]
        )
        st.text_area(
            "미리보기",
            value=preview[:5000],
            height=220,
            disabled=True,
            label_visibility="collapsed",
        )

    if "pdf_chat_messages" not in st.session_state:
        st.session_state.pdf_chat_messages = []

    if st.button("PDF 대화 초기화", width="content"):
        st.session_state.pdf_chat_messages = []

    for message in st.session_state.pdf_chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "예: 이 문서의 핵심 내용을 요약해줘",
        key="pdf_chat_input",
    )
    if not question:
        return

    st.session_state.pdf_chat_messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not api_key:
            answer = "OpenAI API Key를 사이드바의 AI 설정에 입력하면 PDF 내용 기반으로 답변할 수 있습니다."
            st.warning(answer)
        else:
            context = build_pdf_context(chunks, question)
            if not context:
                answer = "PDF에서 질문과 관련된 텍스트를 찾지 못했습니다."
                st.warning(answer)
            else:
                with st.spinner("GPT가 PDF 내용을 읽고 답변하는 중입니다..."):
                    try:
                        answer = ask_pdf_chatbot(
                            api_key=api_key,
                            question=question,
                            context=context,
                            history=st.session_state.pdf_chat_messages[:-1],
                            filename=uploaded_pdf.name,
                        )
                        st.markdown(answer)
                    except Exception as exc:
                        answer = f"API 호출 중 오류가 발생했습니다: {exc}"
                        st.error(answer)

    st.session_state.pdf_chat_messages.append({"role": "assistant", "content": answer})


def render_mail_report(
    summary: pd.DataFrame,
    data: pd.DataFrame,
    period_label: str,
    interval_label: str,
) -> None:
    st.subheader("SMTP 메일 보고서")
    st.caption("현재 수집한 주식 데이터와 최신 뉴스로 보고서를 만들고 SMTP로 전송합니다.")

    if "smtp_provider" not in st.session_state:
        st.session_state.smtp_provider = "Gmail"

    provider = st.selectbox(
        "SMTP 제공자",
        options=list(SMTP_PRESETS.keys()),
        key="smtp_provider",
    )
    preset = SMTP_PRESETS[provider]
    if st.session_state.get("smtp_provider_last") != provider:
        st.session_state.smtp_host = preset["host"]
        st.session_state.smtp_port = preset["port"]
        st.session_state.smtp_starttls = preset["starttls"]
        st.session_state.smtp_provider_last = provider

    col1, col2 = st.columns(2)
    with col1:
        sender_email = st.text_input(
            "보내는 계정",
            key="smtp_sender_email",
            placeholder="example@gmail.com",
        )
        app_password = st.text_input(
            "앱 비밀번호",
            type="password",
            key="smtp_app_password",
            placeholder="앱 비밀번호",
        )
        recipient_email = st.text_input(
            "받는 메일",
            key="smtp_recipient_email",
            placeholder="receiver@example.com",
        )
    with col2:
        smtp_host = st.text_input(
            "SMTP 서버",
            key="smtp_host",
            placeholder="smtp.gmail.com",
        )
        smtp_port = st.number_input(
            "SMTP 포트",
            min_value=1,
            max_value=65535,
            key="smtp_port",
        )
        use_starttls = st.checkbox(
            "STARTTLS 사용",
            key="smtp_starttls",
        )

    default_subject = f"[주식 리포트] {pd.Timestamp.now(tz=ZoneInfo('Asia/Seoul')).strftime('%Y-%m-%d %H:%M')}"
    subject = st.text_input(
        "메일 제목",
        value=st.session_state.get("smtp_subject", default_subject),
        key="smtp_subject",
    )

    if st.button("뉴스 캐시 새로고침", width="content"):
        load_stock_news.clear()

    with st.spinner("최신 뉴스를 수집하는 중입니다..."):
        news = load_stock_news(summary["티커"].tolist())

    report_text = build_report_text(summary, data, news, period_label, interval_label)

    col3, col4, col5 = st.columns([1, 1, 3])
    col3.metric("수집 뉴스", f"{len(news)}건")
    col4.metric("대상 종목", f"{summary['티커'].nunique()}개")
    if not news.empty:
        newest_time = news["PublishedAt"].dropna().max()
        newest_time_label = newest_time.strftime("%m-%d %H:%M") if pd.notna(newest_time) else "-"
        col5.metric("최신 뉴스 시각", newest_time_label)

    with st.expander("뉴스 미리보기", expanded=False):
        if news.empty:
            st.info("표시할 뉴스가 없습니다.")
        else:
            preview_news = news.copy()
            preview_news["PublishedAt"] = preview_news["PublishedAt"].dt.strftime("%Y-%m-%d %H:%M")
            st.dataframe(
                preview_news[["Name", "PublishedAt", "Publisher", "Title", "Url"]],
                width="stretch",
                hide_index=True,
            )

    st.text_area(
        "보고서 미리보기",
        value=report_text,
        height=420,
        key="report_preview",
    )

    if st.button("메일 보내기", width="stretch"):
        missing_fields = [
            label
            for label, value in [
                ("보내는 계정", sender_email),
                ("앱 비밀번호", app_password),
                ("받는 메일", recipient_email),
                ("SMTP 서버", smtp_host),
                ("메일 제목", subject),
            ]
            if not str(value).strip()
        ]
        if missing_fields:
            st.error("다음 항목을 입력해 주세요: " + ", ".join(missing_fields))
            return

        with st.spinner("SMTP 서버로 메일을 전송하는 중입니다..."):
            try:
                send_report_email(
                    smtp_host=smtp_host.strip(),
                    smtp_port=int(smtp_port),
                    sender_email=sender_email.strip(),
                    app_password=app_password,
                    recipient_email=recipient_email.strip(),
                    subject=subject.strip(),
                    report_text=report_text,
                    use_starttls=use_starttls,
                )
                st.success("메일 전송이 완료되었습니다.")
            except Exception as exc:
                st.error(f"메일 전송 중 오류가 발생했습니다: {exc}")


def render_news_tab(tickers: list[str]) -> None:
    st.subheader("실시간 기업 뉴스")
    st.caption("yfinance를 통해 수집된 각 기업의 최신 뉴스 및 공시를 조회합니다.")

    col1, col2 = st.columns([3, 1])
    with col1:
        options = ["전체 종목"] + [STOCKS[t] for t in tickers if t in STOCKS]
        selected_filter_name = st.selectbox("종목 필터", options=options, key="news_tab_filter")
    with col2:
        st.write("")
        st.write("")
        if st.button("뉴스 새로고침", key="news_tab_refresh", use_container_width=True):
            load_stock_news.clear()
            st.rerun()

    with st.spinner("최신 뉴스를 수집하는 중입니다..."):
        news = load_stock_news(tickers)

    if news.empty:
        st.info("수집된 뉴스가 없습니다.")
        return

    if selected_filter_name != "전체 종목":
        filter_ticker = next((t for t, name in STOCKS.items() if name == selected_filter_name), None)
        if filter_ticker:
            display_news = news[news["Ticker"] == filter_ticker]
        else:
            display_news = news
    else:
        display_news = news

    if display_news.empty:
        st.info(f"'{selected_filter_name}' 관련 뉴스가 없습니다.")
        return

    for _, item in display_news.iterrows():
        stock_name = item["Name"]
        published_at = item["PublishedAt"]
        publisher = item["Publisher"] or "Unknown"
        title = item["Title"]
        summary = (item["Summary"] or "").strip()
        url = item["Url"]

        pub_time = published_at.strftime("%Y-%m-%d %H:%M") if pd.notna(published_at) else "시간 미상"

        with st.container(border=True):
            col_header1, col_header2 = st.columns([1, 1])
            with col_header1:
                st.markdown(f"**🏷️ {stock_name}**")
            with col_header2:
                st.markdown(f"<p style='text-align: right; font-size: 0.8rem; color: gray; margin: 0;'>📅 {pub_time} | 📰 {publisher}</p>", unsafe_allow_html=True)
            
            st.markdown(f"#### {title}")
            if summary:
                st.write(summary)
            if url:
                st.markdown(f"[🔗 기사 원문 보기]({url})")


def main() -> None:
    st.title("국내 주식 10종 대시보드")
    st.caption("yfinance에서 KRX 종목의 가격과 거래량을 수집해 시각화합니다.")

    with st.sidebar:
        st.header("데이터 설정")
        selected_names = st.multiselect(
            "종목",
            options=list(STOCKS.values()),
            default=list(STOCKS.values()),
        )
        period_label = st.selectbox("기간", options=list(PERIOD_OPTIONS.keys()), index=3)
        interval_label = st.selectbox("간격", options=list(INTERVAL_OPTIONS.keys()), index=0)

        selected_tickers = [
            ticker for ticker, name in STOCKS.items() if name in selected_names
        ]

        if st.button("캐시 새로고침", width="stretch"):
            st.cache_data.clear()

        st.divider()
        st.header("AI 설정")
        st.text_input(
            "OpenAI API Key",
            type="password",
            placeholder="sk-...",
            key="openai_api_key",
            help="입력한 키는 이 Streamlit 세션에서 API 호출에만 사용하며 파일에 저장하지 않습니다.",
        )

    if not selected_tickers:
        st.info("사이드바에서 최소 1개 이상의 종목을 선택하세요.")
        return

    with st.spinner("yfinance에서 데이터를 수집하는 중입니다..."):
        try:
            data = load_stock_data(
                selected_tickers,
                PERIOD_OPTIONS[period_label],
                INTERVAL_OPTIONS[interval_label],
            )
        except Exception as exc:
            st.error("데이터 수집 중 오류가 발생했습니다.")
            st.exception(exc)
            return

    if data.empty:
        st.warning("수집된 데이터가 없습니다. 기간이나 종목을 바꿔 다시 시도하세요.")
        return

    summary = build_summary(data)
    render_metric_row(summary, data)

    tab_summary, tab_chart, tab_detail, tab_corr, tab_news, tab_chat, tab_news_chat, tab_pdf, tab_mail, tab_raw = st.tabs(
        ["요약", "수익률 차트", "종목 상세", "상관관계", "뉴스", "GPT 챗봇", "뉴스 챗봇", "PDF 챗봇", "메일 보고서", "원본 데이터"]
    )

    with tab_summary:
        render_summary_table(summary)

    with tab_chart:
        render_performance_chart(data)

    with tab_detail:
        available_names = [name for name in STOCKS.values() if name in selected_names]
        selected_name = st.selectbox("상세 종목", available_names)
        render_stock_detail(data, selected_name)

    with tab_corr:
        render_correlation(data)

    with tab_news:
        render_news_tab(selected_tickers)

    with tab_chat:
        render_chatbot(summary, data, period_label, interval_label)

    with tab_news_chat:
        render_news_chatbot(selected_tickers)

    with tab_pdf:
        render_pdf_chatbot()

    with tab_mail:
        render_mail_report(summary, data, period_label, interval_label)

    with tab_raw:
        st.download_button(
            "CSV 다운로드",
            data=build_download(data),
            file_name="korean_stocks_yfinance.csv",
            mime="text/csv",
        )
        st.dataframe(data.sort_values(["Date", "Ticker"], ascending=[False, True]), width="stretch")


if __name__ == "__main__":
    main()
