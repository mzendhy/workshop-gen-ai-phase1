import os
from dataclasses import dataclass
from dotenv import load_dotenv
from crewai import Agent, Crew, LLM, Process, Task
from backend.tools import ResearchSummaryTool, SEOAnalyserTool, WordCountTool

load_dotenv()


@dataclass
class ContentBrief:
    topic: str
    audience: str
    tone: str  # "professional", "conversational", "technical", "educational"
    target_words: int
    primary_keyword: str


def get_openrouter_llm(model: str | None = None) -> LLM:
    chosen_model = model or os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini")
    if not chosen_model.startswith("openrouter/"):
        chosen_model = f"openrouter/{chosen_model}"

    return LLM(
        model=chosen_model,
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
        temperature=0.7,
    )


def build_crew(brief: ContentBrief, model: str | None = None) -> Crew:
    """Assemble a CrewAI crew for a given content brief using OpenRouter."""
    llm = get_openrouter_llm(model)

    # ── Tools ─────────────────────────────────────────────────────────────────
    word_count_tool = WordCountTool()
    seo_tool = SEOAnalyserTool()
    research_tool = ResearchSummaryTool()

    # ── Agents ────────────────────────────────────────────────────────────────
    researcher = Agent(
        role="Senior Content Researcher",
        goal=f"Research '{brief.topic}' thoroughly for a {brief.audience} audience and produce a structured research brief.",
        backstory=(
            "You are a meticulous researcher with a talent for finding the most relevant "
            "facts, statistics, and insights. You understand what different audiences care about and "
            "tailor your research brief accordingly. You always cite specific data points."
        ),
        llm=llm,
        tools=[research_tool],
        verbose=False,
        allow_delegation=False,
        max_iter=4,
    )

    writer = Agent(
        role="Expert Content Writer",
        goal=f"Write a {brief.target_words}-word {brief.tone} article about '{brief.topic}' for {brief.audience}.",
        backstory=(
            "You are an experienced technical and content writer who transforms research "
            "into compelling, well-structured articles. You write in active voice, use concrete examples, "
            "and structure content with clear headings and logical flow. You always hit word count targets."
        ),
        llm=llm,
        tools=[word_count_tool],
        verbose=False,
        allow_delegation=False,
        max_iter=5,
    )

    editor = Agent(
        role="Senior Content Editor",
        goal="Edit the article for clarity, accuracy, flow, and audience fit. Produce a polished final draft.",
        backstory=(
            "You are a sharp editor who improves content without losing the author's voice. "
            "You fix logical gaps, improve transitions, eliminate redundancy, and ensure every paragraph "
            "earns its place. You flag factual claims that need verification."
        ),
        llm=llm,
        tools=[word_count_tool],
        verbose=False,
        allow_delegation=False,
        max_iter=4,
    )

    seo_specialist = Agent(
        role="SEO Content Specialist",
        goal=f"Optimise the article for search engines targeting the keyword '{brief.primary_keyword}'.",
        backstory=(
            "You are an SEO specialist who improves content discoverability without "
            "compromising readability. You optimise title tags, add keyword variations, improve heading "
            "structure, and add internal linking suggestions. You never keyword-stuff."
        ),
        llm=llm,
        tools=[seo_tool, word_count_tool],
        verbose=False,
        allow_delegation=False,
        max_iter=4,
    )

    # ── Tasks ─────────────────────────────────────────────────────────────────
    research_task = Task(
        description=(
            f'Research the topic: "{brief.topic}"\n'
            f"Target audience: {brief.audience}\n"
            f"Primary keyword: {brief.primary_keyword}\n\n"
            "Use the Research Topic Summariser tool, then expand on its output with your own analysis.\n"
            "Produce a structured research brief including:\n"
            "1. Core concepts and definitions the audience needs to understand\n"
            "2. Key facts and statistics (with sources where possible)\n"
            "3. Common misconceptions to address\n"
            f"4. Practical angles most relevant to {brief.audience}\n"
            "5. Recommended article structure (outline with H2 sections)"
        ),
        expected_output=(
            "A comprehensive research brief in markdown format with:\n"
            "- Executive summary (3 sentences)\n"
            "- Core concepts section\n"
            "- Statistics and data points\n"
            "- Recommended article outline with 4-6 H2 sections\n"
            "- Notes on audience expectations"
        ),
        agent=researcher,
    )

    writing_task = Task(
        description=(
            "Write a complete article based on the research brief provided.\n"
            f"Topic: {brief.topic}\n"
            f"Audience: {brief.audience}\n"
            f"Tone: {brief.tone}\n"
            f"Target word count: {brief.target_words} words (±10%)\n"
            f"Primary keyword: {brief.primary_keyword}\n\n"
            "Requirements:\n"
            "- Use the research brief's recommended outline\n"
            f"- Write in {brief.tone} tone throughout\n"
            "- Include a compelling H1 title and introduction that hooks the reader\n"
            "- Use H2 and H3 headings to structure content\n"
            "- Include at least 2 practical examples or case studies\n"
            "- End with a clear conclusion and call to action\n"
            "- Use the Word and Readability Analyser tool to verify word count before submitting"
        ),
        expected_output=f"A complete, well-structured article of {brief.target_words} words in markdown format.",
        agent=writer,
        context=[research_task],
    )

    editing_task = Task(
        description=(
            "Edit the article for publication quality.\n"
            "Review and improve:\n"
            "1. Opening hook - does it immediately engage the target audience?\n"
            "2. Logical flow - does each section lead naturally to the next?\n"
            "3. Clarity - remove jargon, simplify complex sentences where possible\n"
            "4. Accuracy - flag any claims that seem unsupported\n"
            "5. Conciseness - cut any padding or repetition\n"
            "6. Consistency - uniform terminology and formatting throughout\n\n"
            "Use the Word and Readability Analyser tool to verify readability metrics.\n"
            "Preserve the author's voice - improve, don't rewrite."
        ),
        expected_output=(
            "The polished, edited article in markdown format plus a short editor's note "
            "(3-5 bullet points) summarising the key changes made."
        ),
        agent=editor,
        context=[writing_task],
    )

    seo_task = Task(
        description=(
            "Optimise the edited article for SEO.\n"
            f'Primary keyword: "{brief.primary_keyword}"\n\n'
            "Tasks:\n"
            "1. Run the SEO Keyword Analyser tool on the article\n"
            "2. Optimise the H1 title to include the primary keyword naturally\n"
            "3. Ensure the primary keyword appears in the first 100 words\n"
            "4. Add 2-3 semantic keyword variations throughout (do not keyword-stuff)\n"
            "5. Suggest a meta description (150-160 characters) that includes the keyword\n"
            '6. Add a "Key Takeaways" section at the top if not already present\n'
            "7. Ensure all H2 headings are descriptive and scannable\n"
            "8. Add a final SEO report showing score and remaining recommendations"
        ),
        expected_output=(
            "The SEO-optimised article in markdown format, followed by:\n"
            "- Suggested meta description\n"
            "- SEO analysis report from the tool\n"
            "- List of any remaining improvement suggestions"
        ),
        agent=seo_specialist,
        context=[editing_task],
    )

    # ── Crew ──────────────────────────────────────────────────────────────────
    return Crew(
        agents=[researcher, writer, editor, seo_specialist],
        tasks=[research_task, writing_task, editing_task, seo_task],
        process=Process.sequential,
        verbose=False,
        memory=False,
    )
