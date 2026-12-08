"""Use verified archived wind and receptor bearings for a feasibility-only flow check."""

import csv
from math import atan2,cos,degrees,hypot,radians,sin

from .v78_roster import write_csv
from .v84_acquire import OUT as V84
from .v85_acquire import OUT


def sector(east,north,bearing,distance,angular_limit=45):
    u=(east,north)
    angles=radians(bearing)
    along=u[0]*sin(angles)+u[1]*cos(angles)
    cross=u[0]*cos(angles)-u[1]*sin(angles)
    direction=degrees(atan2(abs(cross),along)) if hypot(*u)>0 else None
    qualifies=direction is not None and along>0 and direction<=angular_limit
    return dict(along_wind_m_s=along,cross_wind_m_s=cross,absolute_misalignment_deg=direction,
                downwind_sector=qualifies,kinematic_time_seconds=1000*distance/along if qualifies else None)


def run():
    with (V84/'V84_HRRR_POINT_CHECK.csv').open(newline='',encoding='utf-8-sig') as stream:
        weather={r['site']:r for r in csv.DictReader(stream)}
    with (V84/'V84_AQS_GAS_QUALIFICATION.csv').open(newline='',encoding='utf-8-sig') as stream:
        gas={x['cluster']:x for x in csv.DictReader(stream) if x['parameter']=='42401'}
    results=[]
    for name,row in gas.items():
        flow=weather[name+'_source']
        terms=sector(float(flow['wind_east_m_s']),float(flow['wind_north_m_s']),
                     float(row['source_to_receptor_bearing']),float(row['source_distance_km']))
        results.append(dict(cluster=name,site=row['site'],valid_utc=flow['valid_time'],**terms,
                            mixing_height_qualified=False,stack_height_flow_qualified=False,
                            evidence='SINGLE_NEAR_SURFACE_ARCHIVED_FORECAST_GEOMETRY'))
    write_csv(OUT/'V85_TRANSPORT_GEOMETRY_SCREEN.csv',results)
    return results


if __name__=='__main__':
    run()
