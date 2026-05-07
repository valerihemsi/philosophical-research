from crewai import Agent, Crew, LLM, Process, Task
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent


def build_crew(llm: LLM) -> type:
    @CrewBase
    class ResearchCrew:
        agents: list[BaseAgent]
        tasks: list[Task]

        @agent
        def math_framework_researcher(self) -> Agent:
            return Agent(
                config=self.agents_config["math_framework_researcher"],
                llm=llm,
                verbose=True,
            )

        @agent
        def impartial_spectator(self) -> Agent:
            return Agent(
                config=self.agents_config["impartial_spectator"],
                llm=llm,
                verbose=True,
            )

        @agent
        def integral_synthesizer(self) -> Agent:
            return Agent(
                config=self.agents_config["integral_synthesizer"],
                llm=llm,
                verbose=True,
            )

        @task
        def research_task(self) -> Task:
            return Task(config=self.tasks_config["research_task"])

        @task
        def bias_analysis_task(self) -> Task:
            return Task(config=self.tasks_config["bias_analysis_task"])

        @task
        def synthesis_task(self) -> Task:
            return Task(config=self.tasks_config["synthesis_task"])

        @crew
        def crew(self) -> Crew:
            return Crew(
                agents=self.agents,
                tasks=self.tasks,
                process=Process.sequential,
                verbose=True,
            )

    return ResearchCrew
