from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


ROOT = Path(__file__).parent
GIFTS_PATH = ROOT / "data" / "gifts.csv"
MEDIA_PATH = ROOT / "data" / "media_tags.json"

st.set_page_config(page_title="Подарок по вкусу", page_icon="🎁", layout="wide")


@st.cache_data
def load_data() -> tuple[pd.DataFrame, dict[str, list[str]]]:
    gifts = pd.read_csv(GIFTS_PATH)
    with MEDIA_PATH.open(encoding="utf-8") as file:
        media_tags = json.load(file)
    gifts["available"] = gifts["available"].astype(bool)
    gifts["search_text"] = (
        gifts["name"].fillna("") + " " + gifts["category"].fillna("") + " "
        + gifts["description"].fillna("") + " " + gifts["tags"].fillna("")
    )
    return gifts, media_tags


def find_media_tags(text: str, media_tags: dict[str, list[str]]) -> tuple[list[str], list[str]]:
    normalized = text.casefold()
    found_titles: list[str] = []
    tags: list[str] = []
    for title, title_tags in media_tags.items():
        if title in normalized:
            found_titles.append(title)
            tags.extend(title_tags)
    return list(dict.fromkeys(tags)), list(dict.fromkeys(found_titles))


def rank_gifts(
    gifts: pd.DataFrame,
    recipient_description: str,
    media_text: str,
    extra_interests: str,
    max_price: int,
    available_only: bool,
    max_delivery_days: int,
    gift_style: str,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    media_tags, matched_titles = find_media_tags(media_text, MEDIA_TAGS)
    profile = " ".join([recipient_description, extra_interests, " ".join(media_tags), gift_style])
    profile = profile.strip()
    if not profile:
        profile = "необычное практичное впечатления творчество книги"

    eligible = gifts[gifts["price"] <= max_price].copy()
    if available_only:
        eligible = eligible[eligible["available"]]
    eligible = eligible[eligible["delivery_days"] <= max_delivery_days]
    if eligible.empty:
        return eligible, media_tags, matched_titles

    corpus = eligible["search_text"].tolist() + [profile]
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    matrix = vectorizer.fit_transform(corpus)
    scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()
    eligible["match_score"] = scores

    # Небольшой бонус за буквальное совпадение со вкусами, не дублирующий TF-IDF.
    preference_words = set(profile.casefold().split())
    def overlap_bonus(row: pd.Series) -> float:
        item_words = set((row["category"] + " " + row["tags"]).casefold().split())
        return min(len(preference_words & item_words), 4) * 0.025

    eligible["match_score"] += eligible.apply(overlap_bonus, axis=1)
    eligible = eligible.sort_values(["match_score", "price"], ascending=[False, True])
    return eligible, media_tags, matched_titles


GIFTS, MEDIA_TAGS = load_data()

st.title("🎁 Подарок по вкусу")
st.caption("Подборщик подарков по интересам, любимым медиа, бюджету и срокам доставки.")

with st.sidebar:
    st.header("Ограничения")
    max_price = st.slider("Максимальная цена, ₽", min_value=500, max_value=10000, value=5000, step=500)
    available_only = st.checkbox("Только доступные товары", value=True)
    max_delivery_days = st.slider("Доставить не позже чем через (дней)", 1, 14, 7)
    gift_style = st.selectbox(
        "Какой подарок хочется найти?",
        ["любой", "практичное", "впечатления", "необычное", "творчество", "уют", "коллекция"],
    )

left, right = st.columns(2)
with left:
    recipient_description = st.text_area(
        "Опиши человека своими словами",
        placeholder="Например: любит уютные вечера, собирает красивые вещи, часто читает и не любит бесполезные сувениры",
        height=120,
    )
    extra_interests = st.text_input(
        "Ещё интересы или важные детали",
        placeholder="Например: настольные игры, прогулки, кофе, ручная работа",
    )
with right:
    media_text = st.text_area(
        "Любимые фильмы, книги, сериалы, игры, музыка и исполнители",
        placeholder="Например: Дюна, Гарри Поттер, Radiohead",
        height=120,
        help="Для некоторых популярных названий есть вручную заданные тематические теги. Остальные названия тоже попадут в текстовый поиск.",
    )
    st.info("Подсказка: добавь не только названия, но и что именно человеку в них нравится — атмосфера, музыка, мир или персонажи.")

if st.button("Подобрать подарки", type="primary", use_container_width=True):
    ranked, inferred_tags, matched_titles = rank_gifts(
        GIFTS,
        recipient_description,
        media_text,
        extra_interests,
        max_price,
        available_only,
        max_delivery_days,
        gift_style,
    )

    if ranked.empty:
        st.warning("Под эти ограничения в демо-каталоге ничего не нашлось. Попробуй увеличить бюджет или срок доставки.")
    else:
        if matched_titles:
            st.caption("Распознанные медиа-названия: " + ", ".join(matched_titles))
        if inferred_tags:
            st.caption("Из них добавлены темы: " + ", ".join(inferred_tags))
        st.subheader("Варианты для просмотра")
        st.caption("Рейтинг показывает текстовое совпадение с описанием, а не вероятность, что человеку точно понравится подарок.")
        for _, item in ranked.head(8).iterrows():
            with st.container(border=True):
                title_col, price_col = st.columns([4, 1])
                title_col.markdown(f"### {item['name']}")
                price_col.metric("Цена", f"{int(item['price']):,} ₽".replace(",", " "))
                st.write(item["description"])
                status = "Есть в наличии" if item["available"] else "Нет в наличии"
                st.caption(f"{item['category']} · {status} · доставка около {int(item['delivery_days'])} дн. · совпадение {item['match_score']:.2f}")
                st.caption("Теги: " + item["tags"])

with st.expander("Как работает подбор"):
    st.write(
        "Это первая учебная версия. Она превращает описание человека и характеристики подарков в TF‑IDF-векторы, "
        "считает текстовое сходство и затем применяет жёсткие ограничения по цене, наличию и сроку доставки. "
        "Для части популярных медиа используются простые тематические связи из локального файла."
    )
    st.write(
        "Цены, названия и наличие в каталоге демонстрационные. Они не соответствуют реальному магазину. "
        "В следующей версии можно добавить обратную связь, разнообразие подборки, импорт каталога и проверку качества на примерах."
    )
