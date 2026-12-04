import requests
import time
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent  # BEDROCK/
DATA_DIR     = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"

# TODO CHANGE TO MAKE IT DYNAMIC INSTEAD OF HARDCODED IDs
# idea snowball sampling through match history
# Start from a few players i know are in my target range, including myself.
# Pull their recent matches. Ranked matchmaking pairs people of similar elo, so their opponents will mostly be near my rank.
# Look up each opponent's profile and keep them if their elo is in range and they've played recently.
# Repeat with the new players until you have enough. Store everyone in CSV so i never re-fetch them.

# expert players:
# - Have 50+ ranked matches
# - AND consistently VOD their runs
# - AND are Diamond to Netherite
experts_identifiers = [
    '7c926787-42eb-4e81-9f31-22017697ae3d',  # hackingnoises (Hax)
    '9a8e24df-4c85-49d6-96a6-951da84fa5c4',  # Feinberg
    '17e787d1-d637-4f81-8b29-4f2319db370d',  # Silver
    'a54e3bc4-c635-4b07-a236-b81efbcfe791',  # Infume
    '635f35ee-69ed-4f0c-94ff-26ece4818956',  # edcr
    '2fe70934-e7be-458d-ba74-7c4ac830391c',  # nhb_
    '4cf401d7-b947-4756-b06a-653867d22fca',  # BadGamer
    '253b53d8-32ab-4baf-b5ee-0308d5164ccf',  # Aquacorde
    '70eb9286-e3e2-4153-a8b3-7c8f884f1292',  # 7rowl
    '3c875779-0ab0-400b-8b9e-3936e0dd535b',  # doogile
    'a5d83ff0-4216-4ff1-b862-dedc118c1dae',  # steez
    '7665f76f-431b-41c6-b321-bea16aff913b',  # lowk3y_
    '92b63a39-b36a-445f-a94c-77ae212dcea3',  # bing_pigs (mongey)
    '3b01d4b4-fef1-4f17-8b75-f05c04dd34ef',  # BeefSalad
    'aa5a894a-4d53-40f4-9683-fdfd1ea9c523',  # Pinne (skycrab)
    '562a308b-e86c-4ec0-9438-387860e792cc',  # Oxidiot
    'd7d0b271-1366-47fe-a739-8a444ab51c13',  # JustAltoid
    '2988fcfb-c6b1-41a4-97fa-a915e13b6592',  # AutomattPLUS
    '4d2eb015-44af-45ae-9a2c-a6a7bcbae7a4',  # fruitberries
    '8fc93aec-da5b-4f69-9cf7-6694116eaf11',  # rekrap2
]

# non-expert players:
# - Have 50+ ranked matches
# - AND consistently VOD their runs
# - AND are Iron 1 to Gold 1
non_experts_identifiers = [
    '480afefc-b457-4ef1-a5b2-4431a32b5917',  # CatKaron
    'e44f4cdc-e633-41e7-aff3-6071ac1107d4',  # Ludwig
    'd1c80da2-424d-4ad3-b2a6-3257c6835ff5',  # Glimstory
    '0f27053b-294a-4138-84f9-90d65925f9d6',  # JentzMic
    'c0a52f06-784b-41b9-b8be-8649e93ff493',  # FirstGuy
    '33353d80-e4e1-469f-bcc1-856003e5842a',  # Juicy_Craft
    '6028e131-4ca5-4594-b695-46bf4a6eae3c',  # AnomalousCabbage
    '225246f0-0774-4b46-9a84-f80a8a7bcdb6',  # _BigJam
    '0bba4f71-0b2a-4ab0-8397-da9dfd262e7a',  # SHIVADR0ID
    '1e7dae1a-9457-44ea-80a6-226f91221575',  # rh_v
]

TIMELINE_MAP = {
    'adventure.root': 'kill or be killed by something',
    'projectelo.timeline.blind_travel': 'blind travel',
    'story.shiny_gear': 'Cover Me with Diamonds',
    'nether.find_fortress': 'find fortress',
    'nether.root': 'Enter the Nether dimension',
    'projectelo.timeline.reset': 'reset world',
    'story.mine_stone': 'mine stone',
    'nether.obtain_blaze_rod': 'obtain blaze rod',
    'projectelo.timeline.dragon_death': 'dragon death',
    'nether.find_bastion': 'find bastion',
    'husbandry.root': 'Consume anything that can be consumed',
    'story.enter_the_end': 'enter the end',
    'story.deflect_arrow': 'deflect arrow',
    'end.dragon_breath': 'have dragon breath',
    'nether.get_wither_skull': 'get wither skull',
    'story.form_obsidian': 'Have a block of obsidian',
    'adventure.sleep_in_bed': 'sleep in bed',
    'nether.loot_bastion': 'loot chest in bastion',
    'nether.distract_piglin': 'distract piglin',
    'projectelo.timeline.death_spawnpoint': 'Die after setting a spawnpoint',
    'story.iron_tools': 'Have an iron pickaxe',
    'story.enter_the_nether': 'enter the nether',
    'story.lava_bucket': 'have a lava bucket',
    'story.mine_diamond': 'mine diamond',
    'story.obtain_armor': 'have iron armor',
    'adventure.kill_a_mob': 'kill a mob',
    'projectelo.timeline.death': 'die',
    'adventure.shoot_arrow': 'shoot a mob with a bow',
    'nether.obtain_crying_obsidian': 'have crying obsidian',
    'adventure.ol_betsy': 'shoot a crossbow',
    'end.root': 'Enter the End',
    'story.smelt_iron': 'Have an iron ingot',
    'nether.explore_nether': 'Visit all of the 5 biomes',
    'story.root': 'Have a crafting table',
    'story.follow_ender_eye': 'Enter a stronghold',
    'nether.return_to_sender': 'Kill a ghast by deflecting a ghast fireball',
    'story.upgrade_tools': 'Have a stone pickaxe',
    'adventure.trade': 'Trade with a villager',
}


def parse_variations(variations):
    result = {
        'biome_structure': None,
        'biome_bastion': None,
        'biome_fortress': None,
        'type_structure': None,
        'chest_structure': None,
        'bastion_good_gap': 0,
        'bastion_triple': 0,
        'bastion_single': 0,
        'bastion_small_single': 0,
        'end_tower_caged': None,
        'end_spawn_buried': False,
    }

    for variation in variations:
        parts = variation.split(':')
        if len(parts) < 2:
            continue

        key = ':'.join(parts[:2])
        value = parts[2] if len(parts) > 2 else None

        if key == 'biome:structure':
            result['biome_structure'] = value
        elif key == 'biome:bastion':
            result['biome_bastion'] = value
        elif key == 'biome:fortress':
            result['biome_fortress'] = value
        elif key == 'type:structure':
            result['type_structure'] = value
        elif key == 'chest:structure':
            result['chest_structure'] = value
        elif key == 'bastion:good_gap':
            result['bastion_good_gap'] += 1
        elif key == 'bastion:triple':
            result['bastion_triple'] += 1
        elif key == 'bastion:single':
            result['bastion_single'] += 1
        elif key == 'bastion:small_single':
            result['bastion_small_single'] += 1
        elif key == 'end_tower:caged':
            result['end_tower_caged'] = value
        elif parts[0] == 'end_spawn' and parts[1] == 'buried':
            result['end_spawn_buried'] = True

    return result


def get_match_ids(identifiers, max_matches, param):
    match_vod_map = {}  # match_id -> vod_url

    for ids in identifiers:
        print(f"Fetching matches for {ids}")
        time.sleep(1)
        r = requests.get(
            f'https://api.mcsrranked.com/users/{ids}/matches', params=param
        )
        print(r.status_code)

        if r.status_code != 200:
            continue

        x = 0
        for data in r.json().get('data', []):
            if x >= max_matches:
                print("Done")
                break
            if (
                data['type'] != 2
                or data['gameMode'] != 'default'
                or data['category'] != 'ANY'
            ):
                print("Skipping: wrong type/mode/category")
                continue
            if data['forfeited']:
                print("Skipping: forfeited")
                continue
            if data['result']['uuid'] is None:
                print("Skipping: draw")
                continue

            x += 1
            match_id = data['id']
            winner = data['result']['uuid']

            vod_url = None
            for vod in data['vod']:
                if vod['uuid'] == winner:
                    vod_url = vod['url']
                    break

            match_vod_map[match_id] = vod_url
            print(
                f"{winner} - {data['result']['time'] / 1000}s - "
                f"https://mcsrranked.com/stats/{ids}/{match_id}?matches=ranked&sort=newest"
            )

    return match_vod_map


def get_match_details(match_vod_map, group, param):
    records = []

    for match_id, vod_url in match_vod_map.items():
        print(f"Fetching match {match_id}")
        time.sleep(0.5)
        r = requests.get(
            f'https://api.mcsrranked.com/matches/{match_id}', params=param
        )
        print(r.status_code)

        if r.status_code != 200:
            continue

        data = r.json()['data']
        results = data['result']
        winner = results['uuid']
        total_time = results['time']

        # seed info
        seed_info = data['seed']
        towers = seed_info.get('endTowers', [None, None, None, None])
        variations = parse_variations(seed_info.get('variations', []))

        # build timeline record
        timeline_record = {
            human_name: [] for human_name in TIMELINE_MAP.values()
        }
        for timeline in data['timelines']:
            if timeline['uuid'] != winner:
                continue
            human_name = TIMELINE_MAP.get(timeline['type'])
            if human_name:
                timeline_record[human_name].append(timeline['time'])

        # convert timeline lists to comma separated strings
        timeline_record = {
            k: ', '.join(map(str, v)) if v else None
            for k, v in timeline_record.items()
        }

        record = {
            'match_id': match_id,
            'group': group,
            'winner': winner,
            'total_time_ms': total_time,
            'winner_vod': vod_url,
            'overworld': seed_info.get('overworld'),
            'nether': seed_info.get('nether'),
            'tower_1': towers[0] if len(towers) > 0 else None,
            'tower_2': towers[1] if len(towers) > 1 else None,
            'tower_3': towers[2] if len(towers) > 2 else None,
            'tower_4': towers[3] if len(towers) > 3 else None,
            **variations,
            **timeline_record,
        }

        records.append(record)
        print(f"Recorded match {match_id}")

    return records


if __name__ == '__main__':
    max_non_expert = 50
    max_expert = 25
    params = {
        'count': 100,
        'excludedecay': 'true',
        'type': 2,
        'sort': 'newest',
    }

    non_expert_matches = get_match_ids(
        non_experts_identifiers, max_non_expert, params
    )
    expert_matches = get_match_ids(
        experts_identifiers, max_expert, params
    )

    non_expert_records = get_match_details(non_expert_matches, 'non_expert', params)
    expert_records = get_match_details(expert_matches, 'expert', params)

    all_records = non_expert_records + expert_records
    df = pd.DataFrame(all_records)
    df.to_csv((DATA_DIR / "matches.csv"), index=False)

    print(f"Saved {len(all_records)} matches to matches.csv")