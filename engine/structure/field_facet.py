"""Query-blind facets over explicit, repeated source fields; no task routing."""
from collections import defaultdict
import re

from chart_common import canonical, digest

FIELD = re.compile(r'^([A-Za-z][\w ]{0,31}):\s?(\S.{0,63})$')


def fields(unit):
    result, cursor = [], unit.ref['start']
    for line in unit.text.splitlines(keepends=True):
        body = line.rstrip('\r\n')
        match = FIELD.fullmatch(body)
        if match:
            key, value = match.groups()
            result.append(dict(key=key, value=value, start=cursor,
                               end=cursor + len(body)))
        cursor += len(line)
    return result


def representative_ids(groups, by_id):
    """Two distinct texts nearest each group's TF-IDF centroid."""
    import numpy as np
    from sklearn.feature_extraction.text import TfidfVectorizer
    ids = sorted({uid for group in groups.values() for uid in group})
    positions = {uid: index for index, uid in enumerate(ids)}
    try:
        matrix = TfidfVectorizer().fit_transform([by_id[uid].text for uid in ids])
    except ValueError as exc:
        if 'empty vocabulary' not in str(exc):
            raise
        matrix = None
    result = {}
    for value, members in sorted(groups.items()):
        unique = {}
        for uid in sorted(members):
            unique.setdefault(by_id[uid].text_hash, uid)
        chosen = list(unique.values())
        if matrix is None:
            ranked = chosen
        else:
            # Duplicated source copies do not move the representative centroid.
            local = matrix[[positions[uid] for uid in chosen]]
            center = np.asarray(local.mean(axis=0)).ravel()
            scores = np.asarray(local @ center).ravel()
            ranked = [uid for _, uid in sorted(zip(-scores, chosen))]
        result[value] = ranked[:2]
    return result


def build(snapshot_hash, units):
    """Detect independently within each source, retaining literal keys/values."""
    sources = defaultdict(list)
    for unit in units:
        unit.member()
        ref = unit.ref
        sources[(ref['source_id'], ref['source_version'], ref['source_sha256'])].append(unit)
    facets, census = [], []
    for source_key, rows in sorted(sources.items()):
        by_id = {unit.unit_id: unit for unit in rows}
        if len(by_id) != len(rows):
            raise ValueError('Duplicate unit identity within a source')
        candidates = defaultdict(dict)
        for unit in rows:
            matches = defaultdict(list)
            for field in fields(unit):
                matches[field['key']].append(field)
            for key, occurrences in matches.items():
                if len(occurrences) == 1:
                    candidates[key][unit.unit_id] = occurrences[0]
        accepted = []
        for key, assignments in sorted(candidates.items()):
            groups = defaultdict(list)
            for uid, field in assignments.items():
                groups[field['value']].append(uid)
            coverage = len(assignments) / len(rows)
            if (coverage < .8 or not 2 <= len(groups) <= min(1024, .5 * len(rows))
                    or len(assignments) / len(groups) < 2):
                continue
            medoids = representative_ids(groups, by_id)
            group_rows = []
            for value, ids in sorted(groups.items()):
                members = [dict(by_id[uid].member(), field=assignments[uid]) for uid in sorted(ids)]
                group_rows.append(dict(value=value, members=members, count=len(members),
                    distinct_text_count=len({row['text_sha256'] for row in members}),
                    medoids=[by_id[uid].member() for uid in medoids[value]]))
            identity = digest(canonical([snapshot_hash, source_key, key]))
            facets.append(dict(facet_id=identity, source_key=list(source_key[:2]),
                source_sha256=source_key[2], field=key, groups=group_rows,
                assigned_units=len(assignments), total_units=len(rows), coverage=coverage,
                unassigned_unit_ids=sorted(set(by_id) - set(assignments))))
            accepted.append(key)
        census.append(dict(source_key=list(source_key[:2]), units=len(rows),
            candidate_counts={key: len(value) for key, value in candidates.items()}, accepted_fields=accepted))
    result = dict(schema=1, snapshot_hash=snapshot_hash, facets=facets, census=census,
        thresholds=dict(min_coverage=.8, min_values=2, max_values=1024,
                        max_value_fraction=.5, min_mean_group_size=2, max_value_length=64),
        representative_policy='Two text-distinct records nearest the unique-text TF-IDF centroid; stable ID ties.',
        query_blind=True, provider_calls=0)
    result['sidecar_sha256'] = digest(canonical(result))
    return result


def validate(artifact, snapshot_hash, units):
    body = {key: value for key, value in artifact.items() if key != 'sidecar_sha256'}
    if artifact.get('snapshot_hash') != snapshot_hash or artifact.get('sidecar_sha256') != digest(canonical(body)):
        raise ValueError('Facet snapshot or artifact binding differs')
    expected = build(snapshot_hash, units)
    if artifact != expected:
        raise ValueError('Facet differs from deterministic source construction')
    return artifact
