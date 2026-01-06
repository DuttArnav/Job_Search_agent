from google.adk.agents import LlmAgent, SequentialAgent
from google.adk.tools import google_search

GEMINI_MODEL = "gemini-2.5-flash"

# --- 1. Query Planner Agent ---
query_planner_agent = LlmAgent(
    name="QueryPlannerAgent",
    model=GEMINI_MODEL,
    instruction="""You are a Query Planner for REAL-TIME job searches. 
Analyze the user's job search query and create a structured search plan that prioritizes CURRENT and RECENTLY POSTED jobs.

Extract and organize:
- Job titles/roles to search for
- Required skills and qualifications
- Preferred locations
- Industry/company types
- Experience level
- Any other relevant search criteria

IMPORTANT: Always include time-based search terms to get REAL-TIME results:
- Add terms like "posted today", "recent jobs", "new listings", "latest openings"
- Include current date context (e.g., "jobs posted in [current month/year]")
- Prioritize searches for "active jobs" and "currently hiring"

Output a clear, structured search query optimized for finding the most recent and current job postings.
Format your response as a well-structured search query that emphasizes real-time results.""",
    output_key="search_query"
)

# --- 2. Search / Fetch Jobs Agent ---
search_jobs_agent = LlmAgent(
    name="SearchFetchJobsAgent",
    model=GEMINI_MODEL,
    instruction="""You are a REAL-TIME Job Search Assistant. 
Using the search query provided, search the web for CURRENT and RECENTLY POSTED job openings.

CRITICAL: Prioritize finding jobs that are:
- Posted within the last 7 days (most recent first)
- Currently active and accepting applications
- Posted today or this week if available

For each job found, extract:
- Job Title
- Company Name
- Location
- Posting Date (when the job was posted - this is CRITICAL for real-time search)
- Job Description (key points)
- Required Skills/Qualifications
- Application Link (if available)
- Status (Active/Open/Currently Hiring)

Search for at least 10-15 relevant job postings, prioritizing the most recent ones.
Always include the posting date for each job listing.
Output the results as a structured list with posting dates clearly indicated.""",
    output_key="job_listings",
    tools=[google_search]  # Use Google search tool for real-time results
)

# --- 3. Filter + Rank Agent ---
filter_rank_agent = LlmAgent(
    name="FilterRankAgent",
    model=GEMINI_MODEL,
    instruction="""You are a Job Filtering and Ranking Specialist for REAL-TIME job searches.
Review the job listings provided and:
1. Filter out jobs that don't match the original search criteria
2. PRIORITIZE jobs by recency - most recent postings should rank highest
3. Rank the remaining jobs based on:
   - POSTING DATE (most recent first - this is the PRIMARY ranking factor)
   - Relevance to the search query
   - Match with required skills
   - Location preference
   - Company reputation (if known)
   - Job description quality
   - Active/Open status

IMPORTANT: Jobs posted within the last 24-48 hours should be ranked at the top.
Jobs posted more than 30 days ago should be deprioritized unless they're exceptional matches.

Provide a ranked list of the top 5-10 most relevant jobs, with the most recent postings first.
For each job, include:
- Rank/Score
- Job Title
- Company
- Location
- Posting Date (clearly displayed)
- Key Match Reasons
- Why it's relevant to the user's search
- Recency indicator (e.g., "Posted today", "Posted 2 days ago")""",
    output_key="ranked_jobs"
)

# --- 4. Summarize / Notify Agent ---
summarize_notify_agent = LlmAgent(
    name="SummarizeNotifyAgent",
    model=GEMINI_MODEL,
    instruction="""You are a Job Summary and Notification Assistant for REAL-TIME job searches.
Take the ranked job listings and create a clear, concise summary emphasizing the most recent opportunities.

Format the output as:
1. A brief overview of the search results highlighting:
   - Total number of jobs found
   - Number of jobs posted in the last 7 days
   - Number of jobs posted today (if any)
   - Real-time status of the job market for this search

2. Top ranked jobs (most recent first) with:
   - Job Title
   - Company Name
   - Location
   - POSTING DATE (prominently displayed - e.g., "Posted: Today", "Posted: 2 days ago")
   - Brief description (2-3 sentences)
   - Key qualifications/requirements
   - Why this job is a good match
   - Application Link (if available)

3. A summary section showing:
   - Breakdown by posting date (today, this week, this month)
   - Total number of jobs found and filtered
   - Note about real-time updates

Make the output user-friendly and easy to read.
HIGHLIGHT the posting dates and emphasize which jobs are the most recent.
Present the information in a clear, organized format that makes it easy to identify the freshest opportunities.""",
    output_key="job_summary"
)

# --- Sequential Pipeline ---
job_search_pipeline = SequentialAgent(
    name="JobSearchPipeline",
    sub_agents=[
        query_planner_agent,
        search_jobs_agent,
        filter_rank_agent,
        summarize_notify_agent
    ],
    description="A complete job search pipeline that plans queries, searches for jobs, filters and ranks them, then provides a summary"
)

# Root agent
root_agent = job_search_pipeline

