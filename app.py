"""Streamlit Web Application: Content-Based Movie Recommendation Engine."""

import html

import pandas as pd
import plotly.express as px
import streamlit as st

from movie_recommender.recommender import MovieNotFoundError, get_recommendations, load_recommender_assets

try:
    st.set_page_config(page_title="Movie Recommendation Engine", page_icon="🎬", layout="wide", initial_sidebar_state="expanded")
except Exception:
    pass


@st.cache_resource
def get_recommender_assets():
    return load_recommender_assets()


st.markdown(
    """
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .movie-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.2rem;
        margin-bottom: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.04);
        transition: transform 0.2s;
    }
    .movie-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.08);
    }
    .match-badge {
        background-color: #EEF2FF;
        color: #4F46E5;
        font-weight: 700;
        font-size: 0.85rem;
        padding: 4px 10px;
        border-radius: 20px;
        border: 1px solid #C7D2FE;
    }
    .genre-tag {
        background-color: #F1F5F9;
        color: #475569;
        font-size: 0.8rem;
        padding: 3px 8px;
        border-radius: 6px;
        margin-right: 4px;
    }
</style>
""",
    unsafe_allow_html=True,
)


def main():
    st.markdown('<div class="main-header">🎬 Content-Based Movie Recommendation Engine</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Personalized Discovery via TF-IDF Vectorization & Cosine Similarity</div>', unsafe_allow_html=True)

    try:
        movies_df, sim_matrix = get_recommender_assets()
    except Exception as e:
        st.error(f"⚠️ Error loading movies corpus: {e}")
        st.stop()

    movie_titles = sorted(movies_df["title"].unique().tolist())

    st.sidebar.header("🎯 Movie Selection")

    selected_preset = st.sidebar.selectbox(
        "Quick Showcase Titles",
        [
            "Interstellar",
            "Inception",
            "The Godfather",
            "The Dark Knight",
            "The Matrix",
            "Toy Story",
            "Spirited Away",
            "Saving Private Ryan",
            "Pulp Fiction",
            "Dune: Part Two",
            "Whiplash",
            "Get Out",
            "Parasite",
            "Everything Everywhere All at Once",
        ],
    )

    selected_movie = st.sidebar.selectbox(
        "Or Search Any Movie in Corpus", movie_titles, index=movie_titles.index(selected_preset) if selected_preset in movie_titles else 0
    )

    top_n = st.sidebar.slider("Number of Recommendations", min_value=3, max_value=10, value=5)

    tab1, tab2 = st.tabs(["🍿 Movie Recommendations", "🧠 NLP & Recommendation Engine Mechanics"])

    with tab1:
        try:
            results = get_recommendations(selected_movie, top_n=top_n)
        except MovieNotFoundError as e:
            results = {"status": "not_found", "message": str(e)}

        if results["status"] == "success":
            query_info = results["query_details"]

            # Highlight selected movie banner
            with st.container():
                st.markdown(f"### 🌟 Selected Movie: **{query_info['title']}** ({query_info.get('year', '')})")
                col_q1, col_q2, col_q3 = st.columns([1.5, 2, 3])
                with col_q1:
                    st.write(f"⭐ **Rating:** {query_info['vote_average'] if query_info.get('vote_average') is not None else '—'} / 10")
                    st.write(f"🎬 **Director:** {query_info.get('director', 'N/A')}")
                with col_q2:
                    genres_list = str(query_info.get("genres", "")).split()
                    st.write("**Genres:** " + ", ".join(genres_list))
                    cast_str = str(query_info.get("cast", ""))
                    cast_names = [name.strip() for name in cast_str.split(",") if name.strip()]
                    st.write(f"🎭 **Cast:** {', '.join(cast_names[:4])}")
                with col_q3:
                    st.caption(f"**Synopsis:** {query_info.get('overview', '')}")

            st.divider()
            st.subheader(f"✨ Top {top_n} Recommendations for Fans of '{selected_movie}'")

            recs = results["recommendations"]
            for idx, rec in enumerate(recs, 1):
                genres = str(rec.get("genres", "")).split()
                genre_badges = "".join([f"<span class='genre-tag'>{html.escape(g)}</span>" for g in genres])
                # Escape every corpus field before it goes into raw HTML.
                rec = {k: html.escape(str(v)) if isinstance(v, str) else v for k, v in rec.items()}

                card_html = f"""
                <div class="movie-card">
                    <div style="display: flex; flex-direction: row; align-items: flex-start; gap: 1rem;">
                        <div style="flex: 0.6;">
                            <h2 style='color:#3B82F6; margin:0;'>#{idx}</h2>
                        </div>
                        <div style="flex: 2.8;">
                            <h4 style="margin:0 0 0.5rem 0;"><strong>{rec["title"]}</strong> ({rec.get("year", "")})</h4>
                            <div style="margin-bottom: 0.5rem;">{genre_badges}</div>
                            <p style='margin-top:6px; color:#475569; font-size:0.95rem;'>{rec.get("overview", "")}</p>
                            <div style="font-size:0.8rem; color:#64748B;">🎬 <strong>Director:</strong> {rec.get("director", "N/A")} | 🎭 <strong>Cast:</strong> {rec.get("cast", "N/A")}</div>
                        </div>
                        <div style="flex: 1.2; text-align: right;">
                            <div style="margin-bottom: 0.5rem;"><span class='match-badge'>🎯 {rec.get("similarity_pct", "N/A")} Match</span></div>
                            <div style="font-size: 1.2rem; font-weight: bold; color: #1E293B;">⭐ {rec["vote_average"] if rec.get("vote_average") is not None else "—"}/10</div>
                            <div style="font-size: 0.8rem; color: #64748B;">Rating</div>
                        </div>
                    </div>
                </div>
                """
                st.markdown(card_html, unsafe_allow_html=True)
        else:
            st.warning(f"⚠️ {results.get('message', 'Movie not found in corpus.')}")

    with tab2:
        st.subheader("🔍 How the Content-Based Filtering Works")
        st.markdown("""
        Our recommendation engine calculates cosine proximity across multidimensional semantic metadata vectors:
        
        1. **Metadata Soup Assembly**:
           $$\\text{Soup} = 2 \\times \\text{Genres} + 2 \\times \\text{Director} + \\text{Cast} + \\text{Keywords} + \\text{Overview}$$
        2. **TF-IDF Vectorization**:
           $$\\text{TF-IDF}(t, d, D) = \\text{TF}(t, d) \\times \\log\\left(\\frac{|D|}{1 + |\\{d \\in D : t \\in d\\}|}\\right)$$
        3. **Cosine Similarity Matrix**:
           $$\\text{Similarity}(u, v) = \\frac{\\mathbf{u} \\cdot \\mathbf{v}}{\\|\\mathbf{u}\\| \\|\\mathbf{v}\\|}$$
        """)

        # Interactive Similarity Bar Chart
        if results["status"] == "success":
            rec_df = pd.DataFrame(results["recommendations"])
            if not rec_df.empty and "similarity_score" in rec_df.columns:
                fig = px.bar(
                    rec_df.sort_values(by="similarity_score", ascending=True),
                    x="similarity_score",
                    y="title",
                    orientation="h",
                    title=f"Cosine Similarity Proximity to '{selected_movie}'",
                    labels={"similarity_score": "Cosine Similarity", "title": "Movie Title"},
                    color="similarity_score",
                    color_continuous_scale="Viridis",
                )
                fig.update_layout(height=350, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Select a movie from the corpus to see similarity analysis.")


if __name__ == "__main__":
    main()
