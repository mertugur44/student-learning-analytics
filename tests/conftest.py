"""Shared pytest fixtures for PySpark unit and integration tests."""

from __future__ import annotations

from pathlib import Path

import pytest
from pyspark.sql import SparkSession

from src.spark_session import create_spark_session


@pytest.fixture(scope="session")
def spark() -> SparkSession:
    session = create_spark_session(
        app_name="student-learning-analytics-tests",
        shuffle_partitions=2,
        driver_memory="1g",
    )
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()


@pytest.fixture()
def sample_oulad_dir(tmp_path: Path) -> Path:
    """Create a small, hand-calculated OULAD CSV dataset covering edge cases."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    (raw_dir / "courses.csv").write_text(
        "\n".join(
            [
                "code_module,code_presentation,module_presentation_length",
                "AAA,2013J,268",
                "BBB,2014B,240",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    (raw_dir / "assessments.csv").write_text(
        "\n".join(
            [
                "code_module,code_presentation,id_assessment,assessment_type,date,weight",
                "AAA,2013J,1001,TMA,19,20",
                "AAA,2013J,1002,TMA,54,30",
                "AAA,2013J,1003,Exam,?,50",
                "BBB,2014B,2001,TMA,12,40",
                "BBB,2014B,2002,Exam,?,60",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    (raw_dir / "vle.csv").write_text(
        "\n".join(
            [
                "id_site,code_module,code_presentation,activity_type,week_from,week_to",
                "10,AAA,2013J,oucontent,1,2",
                "11,AAA,2013J,oucontent,?,?",
                "12,AAA,2013J,forumng,?,?",
                "13,AAA,2013J,glossary,1,1",
                "20,BBB,2014B,quiz,1,1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # 4 student-course rows, 3 unique students (101 varies age_band/credits/attempts).
    (raw_dir / "studentInfo.csv").write_text(
        "\n".join(
            [
                (
                    "code_module,code_presentation,id_student,gender,region,"
                    "highest_education,imd_band,age_band,num_of_prev_attempts,"
                    "studied_credits,disability,final_result"
                ),
                "AAA,2013J,101,M,London Region,HE Qualification,?,0-35,0,60,N,Pass",
                "BBB,2014B,101,M,London Region,HE Qualification,?,35-55,1,120,N,Distinction",
                "AAA,2013J,102,F,Scotland,A Level or Equivalent,20-30%,0-35,0,60,N,Withdrawn",
                "AAA,2013J,103,F,Wales,Lower Than A Level,50-60%,35-55,1,60,Y,Fail",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    (raw_dir / "studentRegistration.csv").write_text(
        "\n".join(
            [
                "code_module,code_presentation,id_student,date_registration,date_unregistration",
                "AAA,2013J,101,-30,?",
                "BBB,2014B,101,-15,?",
                "AAA,2013J,102,-20,10",
                "AAA,2013J,103,?,?",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Student 101 AAA: TMA 1001 submitted late (+2 days, score 82), TMA 1002 on time (score '?').
    # Student 101 BBB: TMA 2001 submitted on time (0 days late, score 95).
    # Student 102 AAA: NO submissions.
    # Student 103 AAA: TMA 1001 is_banked=1 (must be excluded from first_assessment & late counts!),
    #                  TMA 1002 non-banked submitted late (+6 days, score 40).
    (raw_dir / "studentAssessment.csv").write_text(
        "\n".join(
            [
                "id_assessment,id_student,date_submitted,is_banked,score",
                "1001,101,21,0,82",
                "1002,101,50,0,?",
                "2001,101,12,0,95",
                "1001,103,-1,1,70",
                "1002,103,60,0,40",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Student 101 AAA: active days -2, 0, 1, 6 -> active_days=4, gaps=[1, 0, 4] -> max_gap=4
    #   Day -2: sites 10 (3) + 11 (2) -> oucontent daily row: total_clicks=5, resource_count=2
    #   Day 0:  site 12 (forumng) 4 clicks
    #   Day 1:  site 13 (glossary -> clicks_other) 1 click
    #   Day 6:  site 10 (oucontent) 5 clicks
    #   Total clicks for 101 AAA = 15 (oucontent=10, forumng=4, other=1)
    # Student 101 BBB: active on day 5 only -> active_days=1, max_inactivity_gap=None, quiz=7
    # Student 102 AAA: ZERO VLE rows -> active_days=0, total_clicks=0, max_inactivity_gap=None
    # Student 103 AAA: exact dup on day 3 (site 10, 4 clicks x2 -> 8 clicks, resource_count=1)
    #   Total raw studentVle clicks = 30; exact duplicate excess clicks = 4 (13.33%)
    (raw_dir / "studentVle.csv").write_text(
        "\n".join(
            [
                "code_module,code_presentation,id_student,id_site,date,sum_click",
                "AAA,2013J,101,10,-2,3",
                "AAA,2013J,101,11,-2,2",
                "AAA,2013J,101,12,0,4",
                "AAA,2013J,101,13,1,1",
                "AAA,2013J,101,10,6,5",
                "BBB,2014B,101,20,5,7",
                "AAA,2013J,103,10,3,4",
                "AAA,2013J,103,10,3,4",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    return raw_dir
