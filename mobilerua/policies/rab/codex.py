"""One bounded Codex agent per RAB rollout, using only public observations."""
import hashlib
import json
import time
import threading
from itertools import count
from pathlib import Path
from mobilerua.policies.rab.app_server import AppServerAgent,append
from mobilerua.transport.rab.files import write_json
from mobilerua.runtime.rab.session import Session
from mobilerua.envs.rab.executor import Executor
from mobilerua.envs.rab.tools.rab_eval import public_status

INSTRUCTIONS='''你通过公开观测和 robo 单原语控制 AgiBot G1 完成 RAB 任务。
使用任务原文、全部 context、当前三路图像、已揭示地图、具名关节和上一条反馈。
最终只返回一行字面量 robo 原语，不返回解释、Markdown 或 Python 程序。
可以调用 rab_public 的当前帧只读 RGB 几何工具。segment 给出 SAM3 掩码；locate 在明确的
水平支撑面上拟合多视角物体几何。支撑面由当前公开 RGB 三角化特征登记。
back_project 必须给出当前 measurement_id 或明确的 support_plane_id；单个像素不能给出距离。
triangulate 可定位两图中同一可见特征。工具失败就调整视角或选择其它动作，不能假装成功。
操作使用有界 IK 与分段关节轨迹。规划预览检查运动学；执行时原生物理碰撞始终生效。contact 标记操作阶段。
默认省略 quaternion 保持当前 TCP 姿态；orientation='free' 明确允许姿态自由，不能同时指定 quaternion。
allow_body=True 可让该臂七关节与躯干升降、俯仰共九关节共同求解；默认 False 保留单臂路线。
control_spec 可查询全部主动关节名称、单位、原生限位、当前值、底盘范围和原语签名。
preview_motion 预览末端目标，可指定 allow_body、orientation、seed 和 speed_scale；preview_joints 预览具名关节配置。
preview_navigation(xy,yaw) 用已揭示地图比较导航距离、转向与预计仿真时间，不执行动作。
导航停滞时查看 motion_phase、waypoint_xy 和 base_motion_feedback；结合当前图像调整手臂净空、站位或撤退方向，再重新预览。
普通输入只列出当前或最近使用的抓取候选；inspect_grasp(grasp_id) 可读取其它已存候选的完整公开记录，旧几何仍需重新观测。
set_body_pose(height=米,pitch=弧度) 可协调身体升降与前倾；set_joint_positions(targets={关节名:原生单位值})
可协调双臂、身体、头部和夹爪，未指定身体/手臂关节保持本次实测姿态，夹爪保持明确开合意图。set_gripper_position 使用原生弧度开度。
drive_base 显式执行短段前后或转向速度，结束制动，按返回位姿确认实际位移；有路径目标时优先 navigate_to。
导航和身体调整会带动双臂。动作前结合当前 RGB 检查双手与周围物体的关系；需要腾出空间时，先显式移动手臂到当前图像中可见的开阔位置，再重新预览身体动作。
preview_joints 的 hand_motion_preview、接触预览的 body_motion_preview 给出当前姿态下双手的地图坐标采样路径；它们是 FK 预测，实际障碍由当前图像判断。
速度比例 speed_scale 在 (0,1] 内，1 为现有轨迹速度。seed 是求解初值，实际动作采用求解得到的关节目标。
身体或夹爪配置变化后重新观测、定位目标并预览。抓取后抬升并看新图验证，不隐式松手。
G1 指面中心与 TCP 有随开度变化的偏置。locate 指定 arm 可返回 tcp_xyz；或用
gripper_pose 指定 arm 将两侧接触点转换为 TCP。使用返回的 TCP 坐标做抓取预检与运动。
需要抓取时，按 preview_grasp 返回的 evidence_workflow 登记同帧物体/手掌基线，闭爪后试提并 verify_grasp。
失败运动的 commanded_joint_feedback 给出实际已下发采样目标与实测误差，trajectory_progress 给出轨迹进度；joint_feedback 保留最终目标。
tracking_stalled 表示当前采样持续未收敛，结合这些关节和新图选择不同姿态或接近方向，不用尚未下发的终点误差猜测卡住关节。
IK 可行而实际误差很大时，先根据新图确认手臂与家具的位置，显式移动到开阔接近点，再短段接触。
同一受阻动作不要重复。可以用 preview_motion 的 allow_body=True、orientation='free' 比较新的通用姿态。
手臂接近躯干/头部或已有跟踪停滞时，用 preview_motion 或 preview_joints 的 diagnose_body=True。
body_clearance_diagnostic 是公开机器人几何诊断；选择无新增自交的预览。若有 joint_space_alternatives，
按提示显式预览和选择具名关节动作；诊断不会擅自改变原来的末端朝向或直线路径。
抓取接近受阻时，preview_grasp(alternatives=True) 比较保持双指接触中点的翻腕与躯干协同候选；
选择 feasible 且 failed_in_this_episode=false 的候选，显式使用其 grasp_id、xyz、quaternion 和 motion_options。
allow_body=True 的候选会带动双手，先用关节预览和当前 RGB 确认周围空间。物体被外部移动后，从新图重新定位并重建抓取预览。
抓取闭合后的下一步优先小幅抬升并用新图核验物体跟随；携物移动前先确认握持及手臂路径净空，放置后开爪并观察物体留在目标区域。
动作 reached 只代表机器人到位。放置后用公开图像确认目标区域、支撑和松手后的稳定状态。
触碰目标旁有需要避开的物体时，可用 preview_motion(show_hand=True) 比较手掌和双指在当前图像中的投影，显式选择净空合适的姿态。若先调整开度，调整后重新测量指面偏置。
按压开关时先正常移动到预接触点，再用短直线 move_to/move_delta(..., contact=True, execution_mode='tap')。
tap 逐步反馈且不追加末端保持；返回后先撤手并观察设备状态，再决定等待或再次按压。用公开目标范围和可见状态判断停止时机。
失败或外部扰动后重新测量相关目标，保留已经完成的阶段，只重做尚未完成的操作。
时间优化：开阔空间的接近或撤离可用 preview_motion 比较 path='joint' 与 path='line'；按图像选择较短的可执行路径。
speed_scale=1 使用公开速度限值；仅在接触附近按当前几何减速。已有有效几何时直接行动，避免重复预览相同目标。
任务计分由原生 owner 决定；宿主在动作结束时制动。
先根据任务原文区分触碰、抓取、放置和观察。用 interaction_intent 记录当前物体、意图和下一步。
触碰要求只需选择可见的相关物体表面，用当前多视角 triangulate 或 RGB 几何获得 point_id，
调用 preview_interaction 比较站位、左右臂与接触方案，再显式选择一条动作。已有方案可行时沿用；
现有候选无解或附近的接近/接触动作实际受阻后，工具会比较升降高度、躯干俯仰与其它接触朝向。
当前站位没有可行接触时，工具也会先搜索原地换手掌朝向的方案，再考虑移动底盘或身体；优先 current_stance=true 且 requires_body_adjustment=false 的可行候选。
预览的预计耗时包含导航、躯干调整和手臂轨迹；优先少移动、无需反复变换身体姿态的可行方案。
选择 kinematic_status=planned 且 failed_in_this_episode=false 的候选，
按 next_step 先导航，或显式 set_body_pose(height=body_height_m,pitch=body_pitch_rad)，每次移动后重新测量目标并预览。
直接接触时使用候选的 tcp_xyz；新增候选给出 quaternion_xyzw 和 path 时显式传入，保留新选择的朝向。
无可行候选时依据 reach 和 diagnostics 改变视角或目标，优先附近明确相关且可达的物体。
先完成附近目标的有效交互，再扩大探索；每次移动都围绕一个当前已观察到的目标，减少纯巡视与连续追加导航。
触碰任务使用接触预览，不需要为取分执行抓取、闭爪或抬升。只读预览不消耗物理步数。
导航到位后优先重看目标、重新定位并尝试交互；每次追加导航说明它对当前目标的必要性。
触碰使用预览中的单个指面参考，抓取使用双指中点参考。运动后坐标需要新观测重新测量。
只把公开图像和动作反馈作为在线证据，物理接触与最终成绩由原生 owner 记录。
原生底盘一次连续原地转向相对本段起始朝向的范围为 ±170°。需要接近 180° 掉头时，先选择有空间的短距离移动，再按新观测转向。navigate_to 的 XY 路径可以选择倒行，通常可省略 yaw；只在任务需要明确最终朝向时指定 yaw。
每次原语完成后等待宿主送新观测，不自行轮询。'''


def tools(*, sam_available=True):
    identity=dict(type='string')
    vector=dict(type='array',items=dict(type='number'),minItems=3,maxItems=3)
    camera=dict(type='string',enum=['head','left','right'])
    arm=dict(type='string',enum=['left','right'])
    quaternion=dict(type='array',items=dict(type='number'),minItems=4,maxItems=4)
    joint_targets=dict(type='object',additionalProperties=dict(type='number'),minProperties=1)
    motion_options=dict(orientation=dict(type='string',enum=['current','free']),
        allow_body=dict(type='boolean'),seed=joint_targets,
        speed_scale=dict(type='number',exclusiveMinimum=0,maximum=1))
    def tool(name,description,properties,required):
        return dict(namespace='rab_public',name=name,description=description,
            inputSchema=dict(type='object',properties=dict(observation_id=identity,**properties),
                required=['observation_id',*required],additionalProperties=False))
    pixel=dict(row=dict(type='integer'),col=dict(type='integer'),camera=camera)
    available = [tool('control_spec','Read-only native G1 controls: all 20 command joints, measured values, units, limits, primitive signatures and 2 base velocity channels. No physics steps.',{},[]),
        tool('preview_navigation','Read-only confirmed public-map route and optimistic simulation-time cost. Compare position-only versus final heading before movement; excludes tracking stalls. No physics steps.',
            dict(xy=dict(type='array',items=dict(type='number'),minItems=2,maxItems=2),yaw=dict(type='number')),['xy']),
        tool('inspect_grasp','Read the complete archived public candidate and closure/release evidence by grasp_id. Returns whether the geometric measurement is current. Does not refresh stale geometry or move.',
            dict(grasp_id=identity),['grasp_id']),
        tool('preview_joints','Read-only FK and sampled paths of BOTH hands. Public arm-to-arm collision checking. diagnose_body=true adds advisory torso/head geometry without changing admission; inspect RGB for scene clearance. No motion.',
            dict(targets=joint_targets,speed_scale=motion_options['speed_scale'],diagnose_body=dict(type='boolean')),['targets']),
        tool('preview_motion','Read-only IK/trajectory preview. show_hand=true projects the palm and both fingers at the endpoint into current RGB views. diagnose_body=true adds torso/head diagnostics. Neither changes path admission. tap previews explicit short-press feedback without endpoint holding.',
            dict(xyz=vector,arm=arm,frame=dict(type='string',enum=['map','base']),quaternion=quaternion,
                 path=dict(type='string',enum=['auto','line','joint']),diagnose_body=dict(type='boolean'),
                 show_hand=dict(type='boolean'),execution_mode=dict(type='string',enum=['standard','tap']),**motion_options),['xyz']),
        tool('segment','Read-only SAM3 mask from the current RGB image. Supply text_prompt OR point=[row,col]. No depth estimation.',
            dict(camera=camera,text_prompt=identity,point=dict(type='array',items=dict(type='integer'),minItems=2,maxItems=2),
                min_score=dict(type='number',minimum=0,maximum=1)),[]),
        tool('support_plane','Register a horizontal support plane from at least three distinct, noncollinear current triangulated support-feature point_ids. Do not use object points.',
            dict(point_ids=dict(type='array',items=identity,minItems=3)),['point_ids']),
        tool('locate','Fit an object from current RGB masks and an explicit horizontal support plane. Supply text_prompt OR mask_ids, one primary mask in camera. A single view gives a shape/height assumption, not measured depth. Quaternion uses G1 tool axes.',
            dict(support_plane_id=identity,camera=camera,text_prompt=identity,arm=arm,
                mask_ids=dict(type='array',items=identity,minItems=1),min_score=dict(type='number',minimum=0,maximum=1)),['support_plane_id']),
        tool('back_project','Read-only: identify a point in a current RGB object measurement OR intersect its calibrated ray with an explicit support plane. Supply exactly one measurement_id/support_plane_id. Plane intersection is not an object surface.',
                 dict(**pixel,measurement_id=identity,support_plane_id=identity),['row','col']),
        tool('gripper_pose','Read-only: two intended object contact points and an approach point in map metres -> selected G1 TCP pose. Compensates the current measured pad-to-TCP offset using public finger mesh bounds. Returns contact center and TCP separately; the reference changes during closure. No motion.',
            dict(finger_points=dict(type='array',items=vector,minItems=2,maxItems=2),approach_point=vector,arm=arm),
            ['finger_points','approach_point','arm']),
        tool('triangulate','Match the SAME visible physical feature in two current cameras. Original pixels are [row,col]. Public calibrated rays give metric XYZ without monocular depth; reject inconsistent correspondences.',
            dict(camera_a=camera,camera_b=camera,pixel_a=dict(type='array',items=dict(type='integer'),minItems=2,maxItems=2),
                pixel_b=dict(type='array',items=dict(type='integer'),minItems=2,maxItems=2)),
            ['camera_a','pixel_a','camera_b','pixel_b']),
        tool('interaction_intent','Record the current observed object, intended interaction and next step without moving. This persists across navigation; it records intent, not task success.',
            dict(description=identity,mode=dict(type='string',enum=['touch','grasp','place','inspect']),next_step=identity),
            ['description','mode','next_step']),
        tool('preview_interaction','Read-only G1 contact preview from a CURRENT object point_id. Compare extra lift/pitch, stances, arms and orientations after IK or physical tracking failure. Avoid candidates flagged failed_in_this_episode. Returns body_height_m, body_pitch_rad, quaternion_xyzw and next_step. Execute preparation explicitly and remeasure. No motion. Checks public arm-to-arm self-intersection; scene contact is not modeled.',
            dict(point_id=identity,description=identity,mode=dict(type='string',enum=['touch','grasp','place']),arm=arm),
            ['point_id','description','mode']),
        tool('preview_grasp','Read-only bounded IK approach/contact/lift preview from current joints. alternatives=true compares finger-swap wrist roll and body-assisted candidates around the same observed contact center, with duration and prior-stall feedback. Select and execute explicit waypoints/motion_options. No motion. Checks public arm-to-arm self-intersection; scene contact is not modeled. Optional object_point_id records a current observed feature for lift verification.',
            dict(xyz=vector,arm=dict(type='string',enum=['left','right']),quaternion=quaternion,
                pregrasp_distance=dict(type='number'),lift_distance=dict(type='number'),object_point_id=identity,
                alternatives=dict(type='boolean'),allow_body=dict(type='boolean'),
                path=dict(type='string',enum=['auto','line','joint'])),['xyz','arm']),
        tool('record_grasp_reference','Read-only evidence registration: bind the SAME visible local object feature and measured hand pose in the CURRENT observation. Use after approach before closing; or begin a fresh short-lift probe after closing. Never select fingers or background. No physical step.',
            dict(grasp_id=identity,point_id=identity),['grasp_id','point_id']),
        tool('verify_grasp','After explicit close and short lift: identify the SAME local object feature. Compares synchronized visual/hand evidence; missing baseline returns unverified. Check wrist RGB for bilateral pad placement and slip. No privileged contact signal.',
            dict(grasp_id=identity,point_id=identity),['grasp_id','point_id']),
        tool('verify_release','After confirmed opening: identify an object feature to record a baseline. Explicitly retreat the hand, then identify the SAME feature in a new observation. Requires object to stay still while the hand departs; a large object-TCP distance alone is insufficient.',
            dict(grasp_id=identity,point_id=identity),['grasp_id','point_id'])]
    return [item for item in available if sam_available or item['name'] not in ('segment','locate')]


def policy_instructions(sam_available,source=None):
    instructions=INSTRUCTIONS
    if not sam_available:
        instructions+='\n本回合使用 RGB 多视角几何：用 triangulate 对应当前图像中的同一特征，结合公开相机标定与 FK 定位。工具表仅包含本回合可用的工具；SAM3 分割服务未配置。'
    if source is not None:
        instructions+=(f"\n\n本回合固定公开任务资料：\n任务原文：{source['instruction']}\n"
                       f"完整公开 context：{source['context']}\n通用技能全文：\n{source['skill']}")
    return instructions


def decision_status(status):
    """Keep current and active evidence in each turn; old evidence is queryable."""
    value={k:v for k,v in status.items() if k not in ('images','instruction','context')}
    candidates=status.get('grasp_candidates',{})
    keep=set(list(candidates)[-4:])
    for arm in ('left','right'):
        active=next((ident for ident,c in reversed(list(candidates.items()))
                     if c['arm']==arm and 'before_tcp' in c and not c.get('release')),None)
        if active:keep.add(active)
    value['grasp_candidates']={ident:c for ident,c in candidates.items()
        if ident in keep or c['observation_id']==status['observation_id']}
    value['grasp_candidate_index']={ident:{k:c.get(k) for k in ('arm','stage','grasp_verified')}
        for ident,c in candidates.items() if ident not in value['grasp_candidates']}
    return value


def decide_current(agent,folder,options,handler,observation,feedback,recovery_count):
    """Recover only an observation-only decision, before any primitive submit."""
    while True:
        try:
            return agent.decide(observation,timeout=600,feedback=feedback),agent,recovery_count
        except (TimeoutError,OSError,RuntimeError)as error:
            append(Path(folder)/'recoveries.jsonl',dict(at=time.time(),
                observation_id=observation['observation_id'],reason=type(error).__name__+': '+str(error),
                recovery_count=recovery_count,physical_request_replayed=False))
            agent.close()
            if agent.stop.is_set() or recovery_count>=2:raise
            recovery_count+=1
            agent=AppServerAgent(Path(folder)/f'recovery_{recovery_count:04d}',options,
                instructions=policy_instructions(options['sam_available'],options.get('task_source')),
                tools=tools(sam_available=options['sam_available']),tool_handler=handler,stop=agent.stop)



def run(run,*,model='gpt-6.2-sol',effort='medium',sam_endpoint=None,max_decisions=200,codex_executable='codex',wall_seconds=1800):
    session=Session(run)
    if session.observation['step']!=0:
        raise ValueError('A fresh native episode at step zero is required for a new policy agent')
    from mobilerua.transport.rab.controller_rpc import executor_for, RemoteExecutor
    from mobilerua.envs.rab.tools.public_geometry import dispatch
    executor=executor_for(session,sam_endpoint)
    folder=session.run/'agent'
    if folder.exists():raise ValueError('Use a fresh agent output directory; no implicit resume')
    public_status(session)
    source=json.loads((session.run/'task_input.json').read_text())
    source['agent_backend']='codex_app_server'
    write_json(session.run/'task_input.json',source)
    def handler(observation,namespace,name,arguments):
        if arguments.get('observation_id')!=session.state['observation_id']:
            raise ValueError('stale_observation')
        args={k:v for k,v in arguments.items()if k!='observation_id'}
        if isinstance(executor,RemoteExecutor):
            return executor.public_tool(name,args,arguments['observation_id'])
        return dispatch(executor,name,args)
    options=dict(executable=codex_executable,model=model,effort=effort,
        event_idle_timeout_s=180,sam_available=bool(sam_endpoint),
        task_source={k:source[k] for k in ('instruction','context','skill')})
    stop=threading.Event()
    timer=threading.Timer(wall_seconds, stop.set)
    timer.daemon=True
    timer.start()
    agent=AppServerAgent(folder,options,
        instructions=policy_instructions(options['sam_available'],options['task_source']),
        tools=tools(sam_available=options['sam_available']),tool_handler=handler,stop=stop)
    recovery_count=0
    stop_reason='model_decision_limit'
    stalled_execution_s=0.
    try:
        for number in count():
            if max_decisions and number>=max_decisions:break
            status=public_status(session)
            if session.state['finished']:break
            if stop.is_set():
                stop_reason='wall_time_limit'
                break
            if(session.run/'stop_policy').exists():
                stop_reason='operator_stop'
                break
            prompt=(f"回合：{session.state['episode_id']}；请求：{number+1}\n"
                     f"当前公开状态与反馈：\n"
                    +json.dumps(decision_status(status),ensure_ascii=False))
            observation=dict(prompt=prompt,images=status['images'],observation_id=status['observation_id'],
                input_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                image_sha256={k:hashlib.sha256(Path(p).read_bytes()).hexdigest()for k,p in status['images'].items()})
            write_json(Path(session.state['observation_directory'])/f'agent_input_{number:04d}.json',observation)
            feedback=None
            for attempt in range(3):
                code,agent,recovery_count=decide_current(agent,folder,options,handler,
                    observation,feedback,recovery_count)
                try:
                    executing_since=time.monotonic()
                    previous_step=session.observation['step']
                    result=executor.submit(code,status['observation_id'])
                    elapsed=time.monotonic()-executing_since
                    stalled_execution_s=(stalled_execution_s+elapsed if
                        session.observation['step']==previous_step and not result.get('ok')else 0.)
                    break
                except (ValueError,SyntaxError)as error:
                    feedback=str(error)
                    if attempt==2:raise
            print(json.dumps(dict(decision=number+1,code=code,result=result,
                step=session.observation['step'],episode_finished=session.state['finished']),ensure_ascii=False),flush=True)
            if stalled_execution_s>=200:
                stop_reason='no_confirmed_control_progress_for_200_execution_seconds'
                break
        if not session.state['finished']:
            write_json(session.run/'policy_limit.json',dict(reason=stop_reason,
                max_decisions=max_decisions,step=session.observation['step'],formal_completion=False,
                stalled_execution_s=stalled_execution_s,model_wait_excluded=True))
    except InterruptedError:
        write_json(session.run/'policy_limit.json',dict(reason='wall_time_limit',
            wall_seconds=wall_seconds,step=session.observation['step'],formal_completion=False))
    except Exception as error:
        write_json(session.run/'policy_exception.json',dict(type=type(error).__name__,reason=str(error),
            step=session.observation['step'],observation_id=session.state['observation_id']))
        raise
    finally:
        timer.cancel()
        try:
            agent.close()
        finally:
            # A pending physical outcome is never repeated. The registered
            # supervisor retains its deadline and ownership for cleanup.
            if session.transport.state['pending']is None and not session.state['closed']:
                session.exchange(dict(op='close'))
    return 0
