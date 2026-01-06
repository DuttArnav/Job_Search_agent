from google.adk.agents import LlmAgent, SequentialAgent
from job_search_agent.agent import job_search_pipeline

GEMINI_MODEL = "gemini-2.5-flash"

# General assistant agent for non-job search queries
general_assistant = LlmAgent(
    model=GEMINI_MODEL,
    name='general_assistant',
    description='A helpful assistant for general questions.',
    instruction='Answer user questions to the best of your knowledge. For job search related queries, delegate to the job search pipeline.',
)

# Root agent that routes between general assistant and job search
# When job search is needed, it will use the job_search_pipeline
root_agent = LlmAgent(
    model=GEMINI_MODEL,
    name='root_agent',
    description='A helpful assistant that can answer general questions and help with job searches.',
    instruction="""You are a helpful assistant that can answer general questions and help with job searches.

When users ask about:
- Finding jobs
- Job search
- Employment opportunities
- Open positions
- Job listings
- Career opportunities

Use the job search pipeline (job_search_pipeline) to help them find relevant job openings.

For all other questions, answer directly to the best of your knowledge.""",
    sub_agents=[job_search_pipeline]  # Connect job search agent as sub-agent
)
