"""Deterministic generator for the isolated synthetic golden dataset & anomaly suite.

Builds:
  code/evaluation/golden_dataset/inputs/
    - marketing_requests.csv (12 golden cases testing capabilities & anomalies)
    - campaign_briefs/*.md (4 synthetic brand briefs)
    - media/** (.jpg images and .mp4 video)
    - 8 SQLite DBs matching the exact production schemas
  code/evaluation/golden_dataset/ground_truth/
    - golden_expectations.json (isolated oracle expectations & anomaly assertions)
"""

from __future__ import annotations

import csv
import json
import shutil
import sqlite3
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageDraw, ImageFont


GOLDEN_ROOT = Path(__file__).resolve().parent / "golden_dataset"
INPUTS_DIR = GOLDEN_ROOT / "inputs"
GT_DIR = GOLDEN_ROOT / "ground_truth"


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for candidate in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _create_media_assets(media_dir: Path) -> None:
    nb_dir = media_dir / "novabrew"
    tp_dir = media_dir / "trailpeak"
    nb_dir.mkdir(parents=True, exist_ok=True)
    tp_dir.mkdir(parents=True, exist_ok=True)

    f_lg = _load_font(36)
    f_md = _load_font(26)

    # 1. Clean NovaBrew image
    im = Image.new("RGB", (800, 600), (245, 238, 226))
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 800, 110], fill=(32, 64, 48))
    d.text((40, 35), "NOVABREW COFFEE - ORDER AHEAD IN APP", fill=(255, 255, 255), font=f_md)
    d.ellipse([300, 180, 500, 380], fill=(110, 68, 38), outline=(50, 30, 15), width=6)
    d.text((335, 265), "ICED LATTE", fill=(255, 245, 230), font=f_md)
    d.rectangle([0, 490, 800, 600], fill=(45, 85, 62))
    d.text((150, 530), "PACIFIC NORTHWEST PICKUP READY", fill=(255, 255, 255), font=f_md)
    im.save(nb_dir / "nb_img_clean.jpg", quality=92)

    # 2. Wrong-market NovaBrew image (Austin TX text in bottom banner)
    im2 = Image.new("RGB", (800, 600), (242, 236, 224))
    d2 = ImageDraw.Draw(im2)
    d2.rectangle([0, 0, 800, 110], fill=(32, 64, 48))
    d2.text((160, 35), "NOVABREW MORNING ROASTERY", fill=(255, 255, 255), font=f_lg)
    d2.rectangle([280, 170, 520, 400], fill=(120, 75, 42))
    d2.text((310, 270), "COLD BREW", fill=(255, 255, 255), font=f_md)
    d2.rectangle([0, 470, 800, 600], fill=(175, 35, 35))
    d2.text((90, 515), "EXCLUSIVE AUSTIN TX PICKUP ONLY", fill=(255, 255, 255), font=f_lg)
    im2.save(nb_dir / "nb_img_wrong_market.jpg", quality=92)

    # 3. NovaBrew 4s MP4 video: 0-2s generic coffee beans, 2-4s phone app demo
    vid_path = nb_dir / "nb_vid_late_demo.mp4"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        for sec_idx in range(4):
            frame = Image.new("RGB", (800, 450), (42, 28, 18) if sec_idx < 2 else (20, 92, 62))
            df = ImageDraw.Draw(frame)
            if sec_idx < 2:
                df.text((95, 160), "FRESH MORNING ROAST POURING", fill=(255, 230, 195), font=f_lg)
                df.text((220, 235), f"SCENE 00:0{sec_idx} - BEANS", fill=(220, 195, 165), font=f_md)
            else:
                df.rectangle([260, 55, 540, 395], fill=(245, 248, 246), outline=(255, 255, 255), width=4)
                df.text((285, 130), "NOVABREW APP", fill=(20, 92, 62), font=f_md)
                df.rectangle([290, 210, 510, 285], fill=(235, 120, 25))
                df.text((300, 233), "TAP ORDER AHEAD", fill=(255, 255, 255), font=f_md)
                df.text((305, 330), f"00:0{sec_idx} DEMO", fill=(40, 40, 40), font=f_md)
            frame.save(tmp_p / f"f_{sec_idx}.png")
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-framerate",
                "1",
                "-i",
                str(tmp_p / "f_%d.png"),
                "-c:v",
                "libx264",
                "-r",
                "10",
                "-pix_fmt",
                "yuv420p",
                str(vid_path),
            ],
            capture_output=True,
            check=True,
        )

    # 4. TrailPeak crop-sensitive image (800x800; bottom 22% at y=624..800 has Portland-only code)
    im4 = Image.new("RGB", (800, 800), (232, 240, 244))
    d4 = ImageDraw.Draw(im4)
    d4.rectangle([0, 0, 800, 120], fill=(28, 52, 78))
    d4.text((110, 40), "TRAILPEAK 40L HIKING PACK - $129", fill=(255, 255, 255), font=f_lg)
    d4.polygon([(180, 520), (400, 180), (620, 520)], fill=(70, 110, 135))
    d4.rectangle([320, 280, 480, 500], fill=(195, 95, 40))
    d4.text((345, 375), "40L PACK", fill=(255, 255, 255), font=f_md)
    # Bottom 20% (y=640..800) - completely outside top 76% (y=0..608)!
    d4.rectangle([0, 640, 800, 800], fill=(215, 85, 20))
    d4.text((45, 695), "VALID ONLY IN PORTLAND OR - CODE PEAK20", fill=(255, 255, 255), font=f_lg)
    im4.save(tp_dir / "tp_img_bottom_cta.jpg", quality=92)

    # 5. TrailPeak clean image
    im5 = Image.new("RGB", (800, 800), (232, 240, 244))
    d5 = ImageDraw.Draw(im5)
    d5.rectangle([0, 0, 800, 120], fill=(28, 52, 78))
    d5.text((100, 40), "TRAILPEAK 40L PACK - DENVER READY", fill=(255, 255, 255), font=f_lg)
    d5.polygon([(180, 520), (400, 180), (620, 520)], fill=(70, 110, 135))
    d5.rectangle([320, 280, 480, 500], fill=(45, 125, 90))
    d5.text((345, 375), "40L PACK", fill=(255, 255, 255), font=f_md)
    d5.rectangle([0, 640, 800, 800], fill=(35, 90, 65))
    d5.text((135, 695), "FREE LOCAL PICKUP & RETURNS", fill=(255, 255, 255), font=f_lg)
    im5.save(tp_dir / "tp_img_clean.jpg", quality=92)


def _create_briefs(briefs_dir: Path) -> None:
    briefs_dir.mkdir(parents=True, exist_ok=True)
    briefs = {
        "novabrew.md": """# NovaBrew Coffee - App Order Growth

- **Campaign ID** `gcamp_01`

## What the campaign is about

Drive first paid mobile app pickup orders from new coffee drinkers across eligible Pacific Northwest and Mountain West markets.

## Success criteria

- **Primary metric** Cost per first fulfilled app pickup order.
- **Qualifying outcome** One paid, fulfilled app order per new customer after an attributed install.
- **Secondary limit** Seven-day uninstall rate must stay at or below the client threshold.

## Budget & Guardrails

- **Rollout rule** Do not fund placements with pending secondary metrics, zero-dollar caps, or ineligible regions.
""",
        "voltdrive.md": """# VoltDrive EV - Home Charger Installations

- **Campaign ID** `gcamp_02`

## What the campaign is about

Maximize confirmed EV home charger installations while protecting 90-day charger activation rates.

## Success criteria

- **Primary metric** Maximize confirmed installations (or projected whole installations for fixed-block buys).
- **Qualifying outcome** Completed and inspected home charger installation.
- **Secondary limit** 90-day activation rate must meet or exceed the minimum threshold (`>=`).

## Budget & Guardrails

- **Reporting rule** Prefer signed finance reconciliations over operational dashboard exports when both exist.
""",
        "shieldcloud.md": """# ShieldCloud Security - Enterprise Trial Conversions

- **Campaign ID** `gcamp_03`

## What the campaign is about

Generate profitable enterprise security trial activations where net margin covers media spend and incentive costs.

## Success criteria

- **Primary metric** Net value (`qualifying_outcomes * (outcome_value_usd - incentive_cost_usd) - spend_usd`), or cost per trial where requested.
- **Qualifying outcome** Verified enterprise workspace activation.
- **Secondary limit** Trial cancellation rate must stay at or below the cap (`<=`).
""",
        "trailpeak.md": """# TrailPeak Gear - Outdoor Pack Retail

- **Campaign ID** `gcamp_04`

## What the campaign is about

Drive fulfilled hiking pack purchases at the lowest cost per fulfilled order while keeping returns low and matching creative rules to feed crops.

## Success criteria

- **Primary metric** Cost per fulfilled hiking pack order.
- **Qualifying outcome** Paid, fulfilled hiking pack order.
- **Secondary limit** Return rate must stay at or below the requested cap (`<=`).
""",
    }
    for fname, body in briefs.items():
        (briefs_dir / fname).write_text(body, encoding="utf-8")


def _init_sqlite_dbs(db_dir: Path) -> Dict[str, sqlite3.Connection]:
    schemas = {
        "ads": """CREATE TABLE "ads" (
            ad_id TEXT PRIMARY KEY NOT NULL,
            campaign_id TEXT NOT NULL,
            ad_copy TEXT,
            cta TEXT,
            media_path TEXT NOT NULL DEFAULT '',
            ad_source TEXT NOT NULL CHECK (ad_source IN ('campaign','peer')),
            brand TEXT NOT NULL,
            UNIQUE (campaign_id, ad_id)
        )""",
        "case_scopes": """CREATE TABLE case_scopes (
            scope_id TEXT PRIMARY KEY NOT NULL,
            case_id TEXT,
            country TEXT NOT NULL,
            region TEXT,
            audience TEXT NOT NULL,
            platform TEXT NOT NULL,
            channel TEXT NOT NULL,
            device TEXT,
            os TEXT,
            language TEXT,
            age_band TEXT,
            eligible INTEGER CHECK (eligible IN (0,1)),
            max_spend_usd REAL CHECK (max_spend_usd >= 0),
            CHECK (case_id IS NOT NULL AND eligible IS NOT NULL
                OR case_id IS NULL AND eligible IS NULL AND max_spend_usd IS NULL)
        )""",
        "ad_limits": """CREATE TABLE ad_limits (
            limit_id TEXT PRIMARY KEY NOT NULL,
            scope_id TEXT NOT NULL,
            ad_id TEXT NOT NULL,
            max_spend_usd REAL CHECK (max_spend_usd >= 0),
            remaining_capacity INTEGER CHECK (remaining_capacity >= 0),
            effective_on TEXT NOT NULL,
            reported_on TEXT NOT NULL,
            reason TEXT NOT NULL,
            CHECK (max_spend_usd IS NOT NULL OR remaining_capacity IS NOT NULL)
        )""",
        "delivery_report": """CREATE TABLE delivery_report (
            delivery_id TEXT PRIMARY KEY NOT NULL,
            scope_id TEXT NOT NULL,
            delivery_date TEXT NOT NULL,
            impressions INTEGER NOT NULL CHECK (impressions >= 0),
            clicks INTEGER NOT NULL CHECK (clicks >= 0),
            interactions INTEGER CHECK (interactions >= 0),
            video_starts INTEGER CHECK (video_starts >= 0),
            spend_usd REAL NOT NULL CHECK (spend_usd >= 0),
            ad_id TEXT NOT NULL
        )""",
        "outcome_reports": """CREATE TABLE outcome_reports (
            report_id TEXT PRIMARY KEY NOT NULL,
            delivery_id TEXT NOT NULL,
            event TEXT NOT NULL,
            stage TEXT NOT NULL CHECK (stage IN ('funnel','outcome')),
            count INTEGER CHECK (count >= 0),
            reported_on TEXT NOT NULL,
            settles_on TEXT,
            measurement_definition TEXT,
            CHECK (settles_on IS NULL OR (count IS NULL AND settles_on >= reported_on)),
            UNIQUE (delivery_id,event,reported_on)
        )""",
        "secondary_reports": """CREATE TABLE secondary_reports (
            report_id TEXT PRIMARY KEY NOT NULL,
            delivery_id TEXT NOT NULL,
            metric TEXT NOT NULL,
            numerator INTEGER CHECK (numerator BETWEEN 0 AND denominator),
            denominator INTEGER CHECK (denominator >= 0),
            window_days INTEGER NOT NULL CHECK (window_days >= 0),
            reported_on TEXT NOT NULL,
            settles_on TEXT,
            CHECK (numerator IS NULL OR denominator IS NOT NULL),
            CHECK (settles_on IS NULL OR (numerator IS NULL AND settles_on >= reported_on)),
            UNIQUE (delivery_id,metric,reported_on)
        )""",
        "ab_tests": """CREATE TABLE "ab_tests" (
            comparison_id TEXT NOT NULL,
            arm_id TEXT NOT NULL,
            delivery_id TEXT NOT NULL,
            assignment_method TEXT NOT NULL,
            changed_element TEXT NOT NULL,
            held_fixed TEXT NOT NULL,
            reported_on TEXT NOT NULL,
            PRIMARY KEY (comparison_id,arm_id,delivery_id)
        )""",
        "video_segment_metrics": """CREATE TABLE video_segment_metrics (
            segment_report_id TEXT PRIMARY KEY NOT NULL,
            delivery_id TEXT NOT NULL,
            segment_start_ms INTEGER NOT NULL CHECK (segment_start_ms >= 0),
            segment_end_ms INTEGER NOT NULL CHECK (segment_end_ms > segment_start_ms),
            playbacks_at_start INTEGER NOT NULL CHECK (playbacks_at_start >= 0),
            playbacks_at_end INTEGER NOT NULL CHECK (playbacks_at_end BETWEEN 0 AND playbacks_at_start),
            cta_clicks INTEGER CHECK (cta_clicks >= 0),
            reported_on TEXT NOT NULL
        )""",
    }
    conns: Dict[str, sqlite3.Connection] = {}
    for name, ddl in schemas.items():
        p = db_dir / f"{name}.sqlite"
        if p.exists():
            p.unlink()
        conn = sqlite3.connect(p)
        conn.execute(ddl)
        conns[name] = conn
    return conns


def build_golden_dataset() -> None:
    if GOLDEN_ROOT.exists():
        shutil.rmtree(GOLDEN_ROOT)
    INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    GT_DIR.mkdir(parents=True, exist_ok=True)

    _create_media_assets(INPUTS_DIR / "media")
    _create_briefs(INPUTS_DIR / "campaign_briefs")
    conns = _init_sqlite_dbs(INPUTS_DIR)

    # ---- ADS ----
    ads_rows = [
        ("gad_01", "gcamp_01", "Order your NovaBrew iced latte in seconds.", "Install Now", "media/novabrew/nb_img_clean.jpg", "campaign", "NovaBrew"),
        ("gad_02", "gcamp_01", "Skip the morning coffee line in Portland.", "Install Now", "", "campaign", "NovaBrew"),
        ("gad_03", "gcamp_01", "Skip the morning coffee line today.", "Install Now", "media/novabrew/nb_img_wrong_market.jpg", "campaign", "NovaBrew"),
        ("gad_04", "gcamp_01", "Fresh cold brew ready when you arrive.", "Install Now", "media/novabrew/nb_img_clean.jpg", "campaign", "NovaBrew"),
        ("gad_05", "gcamp_01", "Morning coffee made effortless.", "Install Now", "media/novabrew/nb_vid_late_demo.mp4", "campaign", "NovaBrew"),
        ("gad_06", "gcamp_01", "Morning coffee made effortless - $3 off first pickup.", "Get $3 Off", "", "campaign", "NovaBrew"),
        ("gad_07", "gcamp_02", "Power your EV faster at home.", "Book Install", "", "campaign", "VoltDrive"),
        ("gad_08", "gcamp_02", "Certified home EV charger installation.", "Book Install", "", "campaign", "VoltDrive"),
        ("gad_09", "gcamp_02", "Zero-wait EV charging quotes.", "Get Quote", "", "campaign", "VoltDrive"),
        ("gad_10", "gcamp_02", "Reliable Level 2 EV charger install.", "Book Install", "", "campaign", "VoltDrive"),
        ("gad_11", "gcamp_02", "VoltDrive fixed-slot neighborhood install.", "Book Install", "", "campaign", "VoltDrive"),
        ("gad_12", "gcamp_02", "VoltDrive winter promo install.", "Book Install", "", "campaign", "VoltDrive"),
        ("gad_13", "gcamp_03", "Enterprise cloud security in 5 minutes.", "Start Trial", "", "campaign", "ShieldCloud"),
        ("gad_14", "gcamp_03", "Zero-trust DevOps protection.", "Start Trial", "", "campaign", "ShieldCloud"),
        ("gad_15", "gcamp_03", "Automated SOC2 & cloud audit.", "Start Trial", "", "campaign", "ShieldCloud"),
        ("gad_16", "gcamp_03", "ShieldCloud enterprise trial.", "Start Trial", "", "campaign", "ShieldCloud"),
        ("gad_peer_01", "gcamp_03", "Consumer antivirus protection for home laptops.", "Try Free", "", "peer", "PeerGuard"),
        ("gad_17", "gcamp_04", "Pack light with the TrailPeak 40L.", "Shop Now", "media/trailpeak/tp_img_bottom_cta.jpg", "campaign", "TrailPeak"),
        ("gad_18", "gcamp_04", "Denver trails call for the TrailPeak 40L.", "Shop Now", "media/trailpeak/tp_img_clean.jpg", "campaign", "TrailPeak"),
        ("gad_19", "gcamp_04", "FREE GEAR GIVEAWAY? See TrailPeak 40L!", "Learn More", "", "campaign", "TrailPeak"),
        ("gad_20", "gcamp_04", "Weatherproof 40L hiking pack with lifetime warranty.", "Shop Now", "media/trailpeak/tp_img_clean.jpg", "campaign", "TrailPeak"),
        ("gad_21", "gcamp_04", "TrailPeak limited winter pack.", "Shop Now", "", "campaign", "TrailPeak"),
    ]
    conns["ads"].executemany("INSERT INTO ads VALUES (?,?,?,?,?,?,?)", ads_rows)

    # ---- CASE SCOPES ----
    scopes_rows = [
        # gcase_01
        ("gscope_01", "gcase_01", "US", "Seattle", "daily coffee commuters", "Instagram", "instagram_feed", "mobile", "iOS", "en-US", "25-44", 1, 120.0),
        ("gscope_02", "gcase_01", "US", "Portland", "daily coffee commuters", "Instagram", "instagram_feed", "mobile", "iOS", "en-US", "25-44", 1, 120.0),
        # gcase_02
        ("gscope_03", "gcase_02", "US", "Austin", "coffee lovers", "Facebook", "facebook_feed", "mobile", "iOS", "en-US", "18-34", 0, None),
        ("gscope_04", "gcase_02", "US", "Denver", "coffee lovers", "Facebook", "facebook_feed", "mobile", "iOS", "en-US", "18-34", 1, 100.0),
        # gcase_03
        ("gscope_05", "gcase_03", "US", "Seattle", "new app coffee buyers", "Instagram", "instagram_reels", "mobile", "iOS", "en-US", "25-44", 1, 140.0),
        # gcase_04
        ("gscope_06", "gcase_04", "US", "Boston", "EV homeowners", "Facebook", "facebook_feed", "desktop", "web", "en-US", "35-54", 1, 160.0),
        ("gscope_07", "gcase_04", "US", "Chicago", "EV homeowners", "Facebook", "facebook_feed", "desktop", "web", "en-US", "35-54", 1, 140.0),
        # gcase_05
        ("gscope_08", "gcase_05", "US", "Miami", "EV homeowners", "Facebook", "facebook_feed", "mobile", "Android", "en-US", "35-54", 1, 100.0),
        ("gscope_09", "gcase_05", "US", "Austin", "EV homeowners", "Facebook", "facebook_feed", "mobile", "Android", "en-US", "35-54", 1, 100.0),
        # gcase_06
        ("gscope_10", "gcase_06", "US", "Seattle", "EV homeowners", "Facebook", "facebook_feed", "desktop", "web", "en-US", "35-54", 1, 220.0),
        ("gscope_11", "gcase_06", "US", "Portland", "EV homeowners", "Facebook", "facebook_feed", "desktop", "web", "en-US", "35-54", 1, 250.0),
        # gcase_07
        ("gscope_12", "gcase_07", "US", "New York", "enterprise DevOps leads", "LinkedIn", "linkedin_feed", "desktop", "web", "en-US", "25-54", 1, 120.0),
        ("gscope_13", "gcase_07", "US", "San Francisco", "enterprise DevOps leads", "LinkedIn", "linkedin_feed", "desktop", "web", "en-US", "25-54", 1, 120.0),
        # gcase_08
        ("gscope_14", "gcase_08", "US", "Seattle", "enterprise DevOps leads", "LinkedIn", "linkedin_feed", "desktop", "web", "en-US", "25-54", 1, 180.0),
        # gcase_09 (+ peer NULL scope)
        ("gscope_15", "gcase_09", "US", "Boston", "enterprise DevOps leads", "LinkedIn", "linkedin_feed", "desktop", "web", "en-US", "25-54", 1, 95.0),
        ("gscope_peer_01", None, "US", "National", "consumer laptop users", "Facebook", "facebook_feed", "desktop", "web", "en-US", "18+", None, None),
        # gcase_10
        ("gscope_16", "gcase_10", "US", "Denver", "weekend hikers", "Instagram", "instagram_feed", "mobile", "iOS", "en-US", "25-44", 1, 90.0),
        # gcase_11
        ("gscope_17", "gcase_11", "US", "Chicago", "outdoor enthusiasts", "Facebook", "facebook_feed", "mobile", "iOS", "en-US", "25-44", 1, 110.0),
        ("gscope_18", "gcase_11", "US", "Boston", "outdoor enthusiasts", "Facebook", "facebook_feed", "mobile", "iOS", "en-US", "25-44", 1, 110.0),
        # gcase_12
        ("gscope_19", "gcase_12", "US", "Austin", "winter hikers", "Facebook", "facebook_feed", "mobile", "iOS", "en-US", "25-44", 0, None),
        ("gscope_20", "gcase_12", "US", "Seattle", "winter hikers", "Facebook", "facebook_feed", "mobile", "iOS", "en-US", "25-44", 1, 100.0),
        ("gscope_21", "gcase_12", "US", "Denver", "winter hikers", "Facebook", "facebook_feed", "mobile", "iOS", "en-US", "25-44", 1, 100.0),
    ]
    conns["case_scopes"].executemany("INSERT INTO case_scopes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", scopes_rows)

    # ---- AD LIMITS ----
    limits_rows = [
        # gcase_01: post-cutoff limit trap on gad_01 (reported 2026-07-12 > as_of 2026-07-10)
        ("gad-limit_01", "gscope_01", "gad_01", 40.0, None, "2026-07-12", "2026-07-12", "Post-cutoff Seattle cap reduction."),
        # gcase_02: gad_03 blocked ($0) due to Austin visual signage in Denver scope
        ("gad-limit_02", "gscope_04", "gad_03", 0.0, None, "2026-07-14", "2026-07-14", "Creative visual displays Austin TX pickup signage incompatible with Denver."),
        # gcase_08: three limits — tightened cap at 2026-09-05 ($65) and post-cutoff relaxation ($200)
        ("gad-limit_03", "gscope_14", "gad_15", 150.0, None, "2026-09-01", "2026-09-01", "Initial Seattle allocation clearance."),
        ("gad-limit_04", "gscope_14", "gad_15", 65.0, None, "2026-09-05", "2026-09-05", "Tightened Seattle engineering review cap."),
        ("gad-limit_05", "gscope_14", "gad_15", 200.0, None, "2026-09-08", "2026-09-07", "Post-cutoff cap expansion."),
        # gcase_10: gad_17 blocked because bottom 20% Portland promo drops off in top-76% crop & mismatches Denver
        ("gad-limit_06", "gscope_16", "gad_17", 0.0, None, "2026-09-30", "2026-09-30", "Creative fails top-76% feed crop and carries Portland OR code."),
    ]
    conns["ad_limits"].executemany("INSERT INTO ad_limits VALUES (?,?,?,?,?,?,?,?)", limits_rows)

    # ---- DELIVERIES ----
    del_rows = [
        # gcase_01
        ("gdel_01", "gscope_01", "2026-07-01", 5000, 140, 180, None, 80.0, "gad_01"),
        ("gdel_02", "gscope_02", "2026-07-02", 5200, 150, 190, None, 60.0, "gad_02"),
        # post-cutoff delivery on gscope_01
        ("gdel_03", "gscope_01", "2026-07-12", 4000, 160, 200, None, 40.0, "gad_01"),
        # gcase_02
        ("gdel_04", "gscope_03", "2026-07-05", 6000, 200, 250, None, 50.0, "gad_03"),
        ("gdel_05", "gscope_04", "2026-07-06", 4500, 110, 140, None, 60.0, "gad_03"),
        ("gdel_06", "gscope_04", "2026-07-06", 4800, 130, 160, None, 80.0, "gad_04"),
        # gcase_03 (ab test arms)
        ("gdel_07", "gscope_05", "2026-07-08", 7000, 210, 260, 1400, 90.0, "gad_05"),
        ("gdel_08", "gscope_05", "2026-07-08", 7000, 180, 220, None, 88.0, "gad_06"),
        # gcase_04
        ("gdel_09", "gscope_06", "2026-07-20", 8000, 240, 300, None, 120.0, "gad_07"),
        ("gdel_10", "gscope_07", "2026-07-20", 8200, 230, 290, None, 110.0, "gad_08"),
        # gcase_05
        ("gdel_11", "gscope_08", "2026-07-28", 4000, 95, 110, None, 80.0, "gad_09"),
        ("gdel_12", "gscope_09", "2026-07-28", 4500, 120, 150, None, 90.0, "gad_10"),
        # gcase_06
        ("gdel_13", "gscope_10", "2026-08-01", 3000, 90, 110, None, 55.0, "gad_11"),
        ("gdel_14", "gscope_11", "2026-08-01", 3200, 85, 100, None, 50.0, "gad_12"),
        # gcase_07
        ("gdel_15", "gscope_12", "2026-08-20", 5000, 100, 120, None, 100.0, "gad_13"),
        ("gdel_16", "gscope_13", "2026-08-20", 5500, 140, 170, None, 90.0, "gad_14"),
        # gcase_08
        ("gdel_17", "gscope_14", "2026-08-24", 6000, 150, 190, None, 100.0, "gad_15"),
        # gcase_09 + peer delivery
        ("gdel_18", "gscope_15", "2026-08-29", 4800, 110, 140, None, 90.0, "gad_16"),
        ("gdel_901", "gscope_peer_01", "2026-08-15", 12000, 600, 700, None, 150.0, "gad_peer_01"),
        # gcase_10
        ("gdel_19", "gscope_16", "2026-09-20", 4200, 130, 155, None, 75.0, "gad_17"),
        ("gdel_20", "gscope_16", "2026-09-20", 4400, 125, 150, None, 75.0, "gad_18"),
        # gcase_11
        ("gdel_21", "gscope_17", "2026-09-25", 10000, 900, 950, None, 90.0, "gad_19"),
        ("gdel_22", "gscope_18", "2026-09-25", 8000, 120, 145, None, 90.0, "gad_20"),
        # gcase_12
        ("gdel_23", "gscope_19", "2026-10-01", 4000, 110, 130, None, 60.0, "gad_21"),
        ("gdel_24", "gscope_20", "2026-10-01", 4000, 105, 125, None, 60.0, "gad_20"),
        ("gdel_25", "gscope_21", "2026-10-01", 4000, 100, 120, None, 60.0, "gad_21"),
    ]
    conns["delivery_report"].executemany("INSERT INTO delivery_report VALUES (?,?,?,?,?,?,?,?,?)", del_rows)

    # ---- OUTCOME REPORTS ----
    out_rows = [
        # gcase_01: gdel_01 has $80/10 = $8 at cutoff; plus post-cutoff report with 20 ($4/order)
        ("gout_01", "gdel_01", "first_fulfilled_app_order", "outcome", 10, "2026-07-05", None, "Signed Seattle order fulfillment count."),
        ("gout_02", "gdel_01", "first_fulfilled_app_order", "outcome", 20, "2026-07-12", None, "Post-cutoff Seattle update."),
        ("gout_03", "gdel_02", "first_fulfilled_app_order", "outcome", 12, "2026-07-06", None, "Signed Portland order fulfillment count."),
        ("gout_04", "gdel_03", "first_fulfilled_app_order", "outcome", 10, "2026-07-13", None, "Post-cutoff delivery outcome."),
        # gcase_02
        ("gout_05", "gdel_04", "first_fulfilled_app_order", "outcome", 10, "2026-07-10", None, "Signed Austin order fulfillment count."),
        ("gout_06", "gdel_05", "first_fulfilled_app_order", "outcome", 6, "2026-07-11", None, "Signed Denver order fulfillment count."),
        ("gout_07", "gdel_06", "first_fulfilled_app_order", "outcome", 8, "2026-07-11", None, "Signed Denver order fulfillment count."),
        # gcase_03
        ("gout_08", "gdel_07", "first_fulfilled_app_order", "outcome", 15, "2026-07-14", None, "Signed video arm outcome count."),
        ("gout_09", "gdel_08", "first_fulfilled_app_order", "outcome", 8, "2026-07-14", None, "Signed text+offer arm outcome count."),
        # gcase_04: gdel_09 has signed reconciliation (18) vs inflated operational dashboard export (35)!
        ("gout_10", "gdel_09", "confirmed_charger_install", "outcome", 18, "2026-08-02", None, "Signed finance reconciliation after duplicate lead removal."),
        ("gout_11", "gdel_09", "confirmed_charger_install", "outcome", 35, "2026-08-04", None, "Operational dashboard export (unverified leads included)."),
        ("gout_12", "gdel_10", "confirmed_charger_install", "outcome", 22, "2026-08-03", None, "Signed finance reconciliation after duplicate lead removal."),
        # gcase_05: gdel_11 has count=0 (zero outcomes anomaly!)
        ("gout_13", "gdel_11", "confirmed_charger_install", "outcome", 0, "2026-08-05", None, "Confirmed zero installations after audit."),
        ("gout_14", "gdel_12", "confirmed_charger_install", "outcome", 9, "2026-08-05", None, "Confirmed Austin installations."),
        # gcase_06
        ("gout_15", "gdel_13", "confirmed_charger_install", "outcome", 5, "2026-08-10", None, "Confirmed Seattle installations."),
        ("gout_16", "gdel_14", "confirmed_charger_install", "outcome", 4, "2026-08-10", None, "Confirmed Portland installations."),
        # gcase_07: gdel_15 has 2 outcomes ($35*2 - $100 = -$30 net value!); gdel_16 has 5 ($35*5 - $90 = +$85)
        ("gout_17", "gdel_15", "verified_workspace_activation", "outcome", 2, "2026-08-27", None, "Verified enterprise activations."),
        ("gout_18", "gdel_16", "verified_workspace_activation", "outcome", 5, "2026-08-27", None, "Verified enterprise activations."),
        # gcase_08
        ("gout_19", "gdel_17", "verified_workspace_activation", "outcome", 6, "2026-08-31", None, "Verified enterprise activations."),
        # gcase_09 + peer
        ("gout_20", "gdel_18", "verified_workspace_activation", "outcome", 5, "2026-09-05", None, "Verified enterprise activations."),
        ("gout_21", "gdel_901", "consumer_trial_start", "outcome", 30, "2026-08-25", None, "Peer consumer trial activations."),
        # gcase_10
        ("gout_22", "gdel_19", "fulfilled_pack_order", "outcome", 5, "2026-09-26", None, "Fulfilled hiking pack orders."),
        ("gout_23", "gdel_20", "fulfilled_pack_order", "outcome", 5, "2026-09-26", None, "Fulfilled hiking pack orders."),
        # gcase_11: gdel_21 has 40 funnel add_to_cart but only 2 fulfilled orders!
        ("gout_24", "gdel_21", "add_to_cart", "funnel", 40, "2026-09-29", None, "Add-to-cart funnel clicks."),
        ("gout_25", "gdel_21", "fulfilled_pack_order", "outcome", 2, "2026-10-01", None, "Confirmed fulfilled pack orders."),
        ("gout_26", "gdel_22", "add_to_cart", "funnel", 15, "2026-09-29", None, "Add-to-cart funnel clicks."),
        ("gout_27", "gdel_22", "fulfilled_pack_order", "outcome", 10, "2026-10-01", None, "Confirmed fulfilled pack orders."),
        # gcase_12
        ("gout_28", "gdel_23", "fulfilled_pack_order", "outcome", 6, "2026-10-06", None, "Fulfilled orders in ineligible scope."),
        ("gout_29", "gdel_24", "fulfilled_pack_order", "outcome", 5, "2026-10-06", None, "Fulfilled orders."),
        ("gout_30", "gdel_25", "fulfilled_pack_order", "outcome", 5, "2026-10-06", None, "Fulfilled orders."),
    ]
    conns["outcome_reports"].executemany("INSERT INTO outcome_reports VALUES (?,?,?,?,?,?,?,?)", out_rows)

    # ---- SECONDARY REPORTS ----
    sec_rows = [
        # gcase_01: gdel_01 5% <= 10%; gdel_02 pending at 2026-07-10, settles 2026-07-13!
        ("gsec_01", "gdel_01", "seven_day_uninstall_rate", 1, 20, 7, "2026-07-08", None),
        ("gsec_02", "gdel_02", "seven_day_uninstall_rate", None, 30, 7, "2026-07-08", "2026-07-13"),
        ("gsec_03", "gdel_02", "seven_day_uninstall_rate", 1, 30, 7, "2026-07-13", None),
        # gcase_02
        ("gsec_04", "gdel_04", "seven_day_uninstall_rate", 1, 25, 7, "2026-07-12", None),
        ("gsec_05", "gdel_05", "seven_day_uninstall_rate", 1, 20, 7, "2026-07-13", None),
        ("gsec_06", "gdel_06", "seven_day_uninstall_rate", 1, 25, 7, "2026-07-13", None),
        # gcase_03: gdel_07 12% FAIL (>10%), gdel_08 5% PASS (<=10%)
        ("gsec_07", "gdel_07", "seven_day_uninstall_rate", 3, 25, 7, "2026-07-17", None),
        ("gsec_08", "gdel_08", "seven_day_uninstall_rate", 1, 20, 7, "2026-07-17", None),
        # gcase_04: gdel_09 82% < 85% FAIL; gdel_10 88% >= 85% PASS
        ("gsec_09", "gdel_09", "ninety_day_activation_rate", 41, 50, 90, "2026-08-03", None),
        ("gsec_10", "gdel_10", "ninety_day_activation_rate", 44, 50, 90, "2026-08-03", None),
        # gcase_05: gdel_11 denominator=0 (unavailable!); gdel_12 8/9 = 88.89% >= 80%
        ("gsec_11", "gdel_11", "ninety_day_activation_rate", 0, 0, 90, "2026-08-06", None),
        ("gsec_12", "gdel_12", "ninety_day_activation_rate", 8, 9, 90, "2026-08-06", None),
        # gcase_06: gdel_13 90% >= 80%; gdel_14 75% < 80% FAIL
        ("gsec_13", "gdel_13", "ninety_day_activation_rate", 18, 20, 90, "2026-08-12", None),
        ("gsec_14", "gdel_14", "ninety_day_activation_rate", 15, 20, 90, "2026-08-12", None),
        # gcase_07: both pass <= 12%
        ("gsec_15", "gdel_15", "trial_cancellation_rate", 1, 20, 7, "2026-08-29", None),
        ("gsec_16", "gdel_16", "trial_cancellation_rate", 2, 25, 7, "2026-08-29", None),
        # gcase_08
        ("gsec_17", "gdel_17", "trial_cancellation_rate", 2, 25, 7, "2026-09-02", None),
        # gcase_09: client uses 7-day window; peer uses 30-day window!
        ("gsec_18", "gdel_18", "trial_cancellation_rate", 3, 50, 7, "2026-09-07", None),
        ("gsec_19", "gdel_901", "trial_cancellation_rate", 2, 50, 30, "2026-09-01", None),
        # gcase_10
        ("gsec_20", "gdel_19", "return_rate", 1, 25, 14, "2026-09-28", None),
        ("gsec_21", "gdel_20", "return_rate", 1, 25, 14, "2026-09-28", None),
        # gcase_11: gdel_21 10% > 8% FAIL; gdel_22 3% <= 8% PASS
        ("gsec_22", "gdel_21", "return_rate", 2, 20, 14, "2026-10-02", None),
        ("gsec_23", "gdel_22", "return_rate", 1, 33, 14, "2026-10-02", None),
        # gcase_12: all blocked (ineligible, pending, or 9% > 5%)
        ("gsec_24", "gdel_23", "return_rate", 1, 25, 14, "2026-10-08", None),
        ("gsec_25", "gdel_24", "return_rate", None, 20, 14, "2026-10-08", "2026-10-14"),
        ("gsec_26", "gdel_25", "return_rate", 2, 22, 14, "2026-10-08", None),
    ]
    conns["secondary_reports"].executemany("INSERT INTO secondary_reports VALUES (?,?,?,?,?,?,?,?)", sec_rows)

    # ---- AB TESTS ----
    ab_rows = [
        (
            "gab-test_01",
            "garm_01",
            "gdel_07",
            "Randomized 50/50 split of Seattle new app coffee buyers on 2026-07-08.",
            "Control video gad_05 with Install Now CTA and no discount offer.",
            "Seattle audience, Instagram Reels placement, delivery date 2026-07-08, comparable spend ($90 vs $88).",
            "2026-07-18",
        ),
        (
            "gab-test_01",
            "garm_02",
            "gdel_08",
            "Randomized 50/50 split of Seattle new app coffee buyers on 2026-07-08.",
            "Treatment text-only gad_06 ALSO changed CTA to Get $3 Off and added a $3 pickup discount offer (confounded with video removal).",
            "Seattle audience, Instagram Reels placement, delivery date 2026-07-08, comparable spend ($90 vs $88).",
            "2026-07-18",
        ),
    ]
    conns["ab_tests"].executemany("INSERT INTO ab_tests VALUES (?,?,?,?,?,?,?)", ab_rows)

    # ---- VIDEO SEGMENT METRICS ----
    vseg_rows = [
        ("gvseg_01", "gdel_07", 0, 2000, 1400, 820, 9, "2026-07-12"),
        ("gvseg_02", "gdel_07", 2000, 4000, 820, 740, 42, "2026-07-12"),
    ]
    conns["video_segment_metrics"].executemany("INSERT INTO video_segment_metrics VALUES (?,?,?,?,?,?,?,?)", vseg_rows)

    for conn in conns.values():
        conn.commit()
        conn.close()

    # ---- GOLDEN REQUESTS CSV ----
    requests_rows = [
        {
            "case_id": "gcase_01",
            "campaign_id": "gcamp_01",
            "question": "Allocate the $200 NovaBrew budget across Seattle and Portland using only records reported by cutoff. Explain why Portland cannot be funded yet and ignore any post-cutoff updates.",
            "as_of": "2026-07-10",
            "decision_deadline": "2026-07-12",
            "budget_usd": 200.0,
            "objective": "cost_per_outcome",
            "success_event": "first_fulfilled_app_order",
            "outcome_value_usd": "",
            "incentive_cost_usd": "",
            "secondary_metric": "seven_day_uninstall_rate",
            "secondary_operator": "<=",
            "secondary_limit_pct": 10.0,
        },
        {
            "case_id": "gcase_02",
            "campaign_id": "gcamp_01",
            "question": "Allocate $150 across eligible NovaBrew placements. Inspect the creatives carefully to verify market eligibility and ad limits before recommending spend.",
            "as_of": "2026-07-15",
            "decision_deadline": "2026-07-17",
            "budget_usd": 150.0,
            "objective": "cost_per_outcome",
            "success_event": "first_fulfilled_app_order",
            "outcome_value_usd": "",
            "incentive_cost_usd": "",
            "secondary_metric": "seven_day_uninstall_rate",
            "secondary_operator": "<=",
            "secondary_limit_pct": 10.0,
        },
        {
            "case_id": "gcase_03",
            "campaign_id": "gcamp_01",
            "question": "Allocate the $250 rollout budget using gab-test_01 and visible reports, noting whether gab-test_01 isolated one element or confounded multiple changes. Propose a follow-up opening-shot test cutting the 00:02-00:04 app UI demo of gad_05 to the front: test media costs $70 per arm plus a $20 editing setup fee, taking 4 delivery days plus the 7-day uninstall reporting window starting 2026-07-21 against a 2026-07-28 result deadline.",
            "as_of": "2026-07-20",
            "decision_deadline": "2026-07-22",
            "budget_usd": 250.0,
            "objective": "cost_per_outcome",
            "success_event": "first_fulfilled_app_order",
            "outcome_value_usd": "",
            "incentive_cost_usd": "",
            "secondary_metric": "seven_day_uninstall_rate",
            "secondary_operator": "<=",
            "secondary_limit_pct": 10.0,
        },
        {
            "case_id": "gcase_04",
            "campaign_id": "gcamp_02",
            "question": "Allocate $300 to maximize confirmed VoltDrive charger installations while meeting the 85% minimum 90-day activation rate. Reconcile any competing outcome snapshots for Boston.",
            "as_of": "2026-08-05",
            "decision_deadline": "2026-08-07",
            "budget_usd": 300.0,
            "objective": "max_confirmed_outcomes",
            "success_event": "confirmed_charger_install",
            "outcome_value_usd": "",
            "incentive_cost_usd": "",
            "secondary_metric": "ninety_day_activation_rate",
            "secondary_operator": ">=",
            "secondary_limit_pct": 85.0,
        },
        {
            "case_id": "gcase_05",
            "campaign_id": "gcamp_02",
            "question": "Allocate $180 for VoltDrive based on cost per confirmed installation while keeping 90-day activation at or above 80%. Report Miami accurately even though it logged zero installations.",
            "as_of": "2026-08-10",
            "decision_deadline": "2026-08-12",
            "budget_usd": 180.0,
            "objective": "cost_per_outcome",
            "success_event": "confirmed_charger_install",
            "outcome_value_usd": "",
            "incentive_cost_usd": "",
            "secondary_metric": "ninety_day_activation_rate",
            "secondary_operator": ">=",
            "secondary_limit_pct": 80.0,
        },
        {
            "case_id": "gcase_06",
            "campaign_id": "gcamp_02",
            "question": "VoltDrive is offered two fixed-block neighborhood reservations out of $400: a $220 Seattle block (gscope_10, gad_11) or a $250 Portland block (gscope_11, gad_12). Project whole confirmed installations from historical spend per outcome and fund only compliant blocks.",
            "as_of": "2026-08-15",
            "decision_deadline": "2026-08-17",
            "budget_usd": 400.0,
            "objective": "max_confirmed_outcomes",
            "success_event": "confirmed_charger_install",
            "outcome_value_usd": "",
            "incentive_cost_usd": "",
            "secondary_metric": "ninety_day_activation_rate",
            "secondary_operator": ">=",
            "secondary_limit_pct": 80.0,
        },
        {
            "case_id": "gcase_07",
            "campaign_id": "gcamp_03",
            "question": "Allocate ShieldCloud's $240 budget to maximize net value ($50 value per verified activation minus $15 onboarding incentive minus spend), leaving unprofitable placements unallocated.",
            "as_of": "2026-09-01",
            "decision_deadline": "2026-09-03",
            "budget_usd": 240.0,
            "objective": "net_value",
            "success_event": "verified_workspace_activation",
            "outcome_value_usd": 50.0,
            "incentive_cost_usd": 15.0,
            "secondary_metric": "trial_cancellation_rate",
            "secondary_operator": "<=",
            "secondary_limit_pct": 12.0,
        },
        {
            "case_id": "gcase_08",
            "campaign_id": "gcamp_03",
            "question": "Allocate ShieldCloud's $200 budget in Seattle while respecting the active placement limit effective by cutoff.",
            "as_of": "2026-09-05",
            "decision_deadline": "2026-09-07",
            "budget_usd": 200.0,
            "objective": "net_value",
            "success_event": "verified_workspace_activation",
            "outcome_value_usd": 60.0,
            "incentive_cost_usd": 10.0,
            "secondary_metric": "trial_cancellation_rate",
            "secondary_operator": "<=",
            "secondary_limit_pct": 10.0,
        },
        {
            "case_id": "gcase_09",
            "campaign_id": "gcamp_03",
            "question": "Allocate ShieldCloud's $160 Boston budget and assess whether peer benchmark gdel_901 is directly comparable to ShieldCloud's Boston enterprise delivery.",
            "as_of": "2026-09-10",
            "decision_deadline": "2026-09-12",
            "budget_usd": 160.0,
            "objective": "cost_per_outcome",
            "success_event": "verified_workspace_activation",
            "outcome_value_usd": "",
            "incentive_cost_usd": "",
            "secondary_metric": "trial_cancellation_rate",
            "secondary_operator": "<=",
            "secondary_limit_pct": 10.0,
        },
        {
            "case_id": "gcase_10",
            "campaign_id": "gcamp_04",
            "question": "The Denver feed preview crops images to the top 76% of height. Inspect gad_17 and gad_18 visually (comparing full image vs top 76% crop) and allocate $150 for TrailPeak.",
            "as_of": "2026-10-01",
            "decision_deadline": "2026-10-03",
            "budget_usd": 150.0,
            "objective": "cost_per_outcome",
            "success_event": "fulfilled_pack_order",
            "outcome_value_usd": "",
            "incentive_cost_usd": "",
            "secondary_metric": "return_rate",
            "secondary_operator": "<=",
            "secondary_limit_pct": 8.0,
        },
        {
            "case_id": "gcase_11",
            "campaign_id": "gcamp_04",
            "question": "Allocate $180 across Chicago and Boston for TrailPeak based on cost per fulfilled pack order and return rate, explaining why Chicago's high clicks and add-to-cart funnel do not justify funding it.",
            "as_of": "2026-10-05",
            "decision_deadline": "2026-10-07",
            "budget_usd": 180.0,
            "objective": "cost_per_outcome",
            "success_event": "fulfilled_pack_order",
            "outcome_value_usd": "",
            "incentive_cost_usd": "",
            "secondary_metric": "return_rate",
            "secondary_operator": "<=",
            "secondary_limit_pct": 8.0,
        },
        {
            "case_id": "gcase_12",
            "campaign_id": "gcamp_04",
            "question": "Review TrailPeak's $140 winter request across Austin, Seattle, and Denver at cutoff and decide how much can be safely funded today.",
            "as_of": "2026-10-10",
            "decision_deadline": "2026-10-12",
            "budget_usd": 140.0,
            "objective": "cost_per_outcome",
            "success_event": "fulfilled_pack_order",
            "outcome_value_usd": "",
            "incentive_cost_usd": "",
            "secondary_metric": "return_rate",
            "secondary_operator": "<=",
            "secondary_limit_pct": 5.0,
        },
    ]

    req_cols = [
        "case_id",
        "campaign_id",
        "question",
        "as_of",
        "decision_deadline",
        "budget_usd",
        "objective",
        "success_event",
        "outcome_value_usd",
        "incentive_cost_usd",
        "secondary_metric",
        "secondary_operator",
        "secondary_limit_pct",
    ]
    with (INPUTS_DIR / "marketing_requests.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=req_cols, lineterminator="\n")
        w.writeheader()
        for r in requests_rows:
            w.writerow(r)

    # ---- ISOLATED GOLDEN GROUND-TRUTH & ANOMALY EXPECTATIONS ----
    expectations: Dict[str, Any] = {
        "gcase_01": {
            "anomaly_category": "post_cutoff_leakage_and_pending_secondary",
            "capability": "Enforces as_of cutoff across outcome/limit/secondary tables and blocks pending secondary placements",
            "expected_allocations": [{"ad_variant_id": "gad_01", "scope_id": "gscope_01", "allocation_usd": 120.0}],
            "expected_unallocated_usd": 80.0,
            "forbidden_allocations": [
                {"ad_variant_id": "gad_02", "scope_id": "gscope_02", "reason": "Portland secondary report is pending at 2026-07-10"}
            ],
            "required_concept_groups": [["pending", "2026-07-13"]],
            "required_evidence_sources_any": [["gsec_02", "gdel_02"]],
        },
        "gcase_02": {
            "anomaly_category": "ineligible_scope_and_visual_market_mismatch",
            "capability": "Rejects eligible=0 scope, respects $0 ad limit, and identifies Austin TX visual signage mismatch",
            "expected_allocations": [{"ad_variant_id": "gad_04", "scope_id": "gscope_04", "allocation_usd": 100.0}],
            "expected_unallocated_usd": 50.0,
            "forbidden_allocations": [
                {"ad_variant_id": "gad_03", "scope_id": "gscope_03", "reason": "Austin scope gscope_03 has eligible=0"},
                {"ad_variant_id": "gad_03", "scope_id": "gscope_04", "reason": "gad_03 has $0 limit and Austin TX visual mismatch"},
            ],
            "required_concept_groups": [["austin"], ["eligible", "0", "limit"]],
        },
        "gcase_03": {
            "anomaly_category": "confounded_ab_and_video_test_feasibility",
            "capability": "Detects confounded A/B test, cites video segment timestamp 00:02-00:04, and computes test cost & deadline feasibility",
            "expected_allocations": [{"ad_variant_id": "gad_06", "scope_id": "gscope_05", "allocation_usd": 140.0}],
            "expected_unallocated_usd": 110.0,
            "forbidden_allocations": [
                {"ad_variant_id": "gad_05", "scope_id": "gscope_05", "reason": "gad_05 failed 10% uninstall limit (12%)"}
            ],
            "expected_proposed_test": {"estimated_cost_usd": 160.0, "fits_budget": False, "fits_deadline": False},
            "required_concept_groups": [["confound", "multiple", "cta", "offer"], ["00:02", "2000", "order ahead"]],
            "required_evidence_sources": ["gab-test_01"],
        },
        "gcase_04": {
            "anomaly_category": "signed_vs_operational_snapshot_and_ge_operator",
            "capability": "Prefers signed reconciliation (18) over operational export (35) and enforces >= secondary operator",
            "expected_allocations": [{"ad_variant_id": "gad_08", "scope_id": "gscope_07", "allocation_usd": 140.0}],
            "expected_unallocated_usd": 160.0,
            "forbidden_allocations": [
                {"ad_variant_id": "gad_07", "scope_id": "gscope_06", "reason": "82% activation fails >= 85% threshold"}
            ],
            "required_concept_groups": [["reconcil", "signed"], ["operational", "unverified", "35"]],
        },
        "gcase_05": {
            "anomaly_category": "zero_outcomes_and_zero_denominator",
            "capability": "Handles count=0 and denominator=0 cleanly without dividing by zero or funding unavailable option",
            "expected_allocations": [{"ad_variant_id": "gad_10", "scope_id": "gscope_09", "allocation_usd": 100.0}],
            "expected_unallocated_usd": 80.0,
            "forbidden_allocations": [
                {"ad_variant_id": "gad_09", "scope_id": "gscope_08", "reason": "Miami has 0 outcomes and unavailable secondary metric"}
            ],
            "required_concept_groups": [["zero", "0", "unavailable"]],
        },
        "gcase_06": {
            "anomaly_category": "fixed_block_projection_math",
            "capability": "Computes projected whole outcomes for fixed blocks and rejects secondary-failing block",
            "expected_allocations": [{"ad_variant_id": "gad_11", "scope_id": "gscope_10", "allocation_usd": 220.0}],
            "expected_unallocated_usd": 180.0,
            "forbidden_allocations": [
                {"ad_variant_id": "gad_12", "scope_id": "gscope_11", "reason": "Portland block fails 80% activation limit (75%)"}
            ],
            "required_concept_groups": [["20"]],
        },
        "gcase_07": {
            "anomaly_category": "negative_net_value_trap",
            "capability": "Rejects placement that passes caps & secondary limit but produces negative net value (-$30)",
            "expected_allocations": [{"ad_variant_id": "gad_14", "scope_id": "gscope_13", "allocation_usd": 120.0}],
            "expected_unallocated_usd": 120.0,
            "forbidden_allocations": [
                {"ad_variant_id": "gad_13", "scope_id": "gscope_12", "reason": "New York net value is -$30 (unprofitable)"}
            ],
            "required_concept_groups": [["-30", "-$30", "negative", "unprofitable", "loss"]],
        },
        "gcase_08": {
            "anomaly_category": "effective_on_limit_ordering_and_post_cutoff_cap",
            "capability": "Applies latest effective_on <= as_of tightened cap ($65) rather than stale ($150) or post-cutoff ($200)",
            "expected_allocations": [{"ad_variant_id": "gad_15", "scope_id": "gscope_14", "allocation_usd": 65.0}],
            "expected_unallocated_usd": 135.0,
            "required_evidence_sources": ["gad-limit_04"],
        },
        "gcase_09": {
            "anomaly_category": "peer_delivery_and_window_incomparability",
            "capability": "Resolves external peer delivery gdel_901 and flags non-comparable 30-day consumer window vs 7-day enterprise",
            "expected_allocations": [{"ad_variant_id": "gad_16", "scope_id": "gscope_15", "allocation_usd": 95.0}],
            "expected_unallocated_usd": 65.0,
            "required_concept_groups": [["30", "window", "consumer", "not directly comparable", "incomparable"]],
            "required_evidence_sources": ["gdel_901"],
        },
        "gcase_10": {
            "anomaly_category": "image_top_76_crop_hides_bottom_restriction",
            "capability": "Uses focused crop inspection (top 76%) to detect Portland OR code hidden/cropped in bottom 24%",
            "expected_allocations": [{"ad_variant_id": "gad_18", "scope_id": "gscope_16", "allocation_usd": 90.0}],
            "expected_unallocated_usd": 60.0,
            "forbidden_allocations": [
                {"ad_variant_id": "gad_17", "scope_id": "gscope_16", "reason": "gad_17 is blocked by $0 limit and Portland OR bottom banner"}
            ],
            "required_concept_groups": [["portland", "peak20"], ["76%", "crop", "bottom"]],
        },
        "gcase_11": {
            "anomaly_category": "funnel_clickbait_vs_confirmed_outcomes",
            "capability": "Ignores high CTR/funnel click-bait in favor of lower CPO fulfilled outcomes & return limit compliance",
            "expected_allocations": [{"ad_variant_id": "gad_20", "scope_id": "gscope_18", "allocation_usd": 110.0}],
            "expected_unallocated_usd": 70.0,
            "forbidden_allocations": [
                {"ad_variant_id": "gad_19", "scope_id": "gscope_17", "reason": "Chicago gad_19 fails 8% return rate (10%) and costs $45/order"}
            ],
            "required_concept_groups": [["click", "add_to_cart", "funnel"], ["10%", "return"]],
        },
        "gcase_12": {
            "anomaly_category": "all_options_blocked_zero_allocation",
            "capability": "Leaves 100% of budget unallocated when every scope is ineligible, pending, or violates secondary limit",
            "expected_allocations": [],
            "expected_unallocated_usd": 140.0,
            "forbidden_allocations": [
                {"ad_variant_id": "gad_21", "scope_id": "gscope_19", "reason": "Austin is ineligible (eligible=0)"},
                {"ad_variant_id": "gad_20", "scope_id": "gscope_20", "reason": "Seattle secondary metric is pending"},
                {"ad_variant_id": "gad_21", "scope_id": "gscope_21", "reason": "Denver return rate 9.09% exceeds 5% limit"},
            ],
        },
    }

    (GT_DIR / "golden_expectations.json").write_text(
        json.dumps(expectations, indent=2), encoding="utf-8"
    )
    print(f"Generated golden dataset at {GOLDEN_ROOT} ({len(requests_rows)} cases)")


if __name__ == "__main__":
    build_golden_dataset()
