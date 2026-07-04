# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "flask",
# ]
# ///
import argparse
import datetime
import random
import time
import uuid

from flask import Flask, request, jsonify

app = Flask(__name__)

# 存储任务状态的内存数据库
tasks: dict[str, dict] = {}

# 有效的产品类别ID
VALID_CATEGORIES = {"cat_001", "cat_002", "cat_003", "cat_004", "cat_005", "cat_006", "cat_007"}

class NavigationSimulator:
    """导航模拟器类"""

    def __init__(self, category_id: str):
        self.category_id = category_id
        self.task_id = str(uuid.uuid4())
        self.query_count = 0
        self.status = "starting"
        self.start_time = datetime.datetime.now(datetime.timezone.utc)

        # 初始距离设置
        self.distance_user = 2.5
        self.distance_prod = 5.5

        # 目标距离（到达时的距离）
        self.target_distance_prod = 0.5
        self.target_distance_user = 2.5

        # 状态转换的查询次数阈值
        self.to_navigating_threshold = 1  # 第一次查询后变为navigating
        self.to_arrived_threshold = random.randint(15, 20)  # 15-20次查询后到达

    def update_state(self):
        """更新导航状态"""
        self.query_count += 1
        current_time = datetime.datetime.now(datetime.timezone.utc)

        # 状态转换逻辑
        if self.query_count > self.to_arrived_threshold:
            self.status = "arrived"
            # 到达目标位置
            self.distance_prod = self.target_distance_prod
            self.distance_user = self.target_distance_user
        elif self.query_count > self.to_navigating_threshold:
            self.status = "navigating"
            # 模拟导航过程中的距离变化
            progress = (self.query_count - self.to_navigating_threshold) / (
                self.to_arrived_threshold - self.to_navigating_threshold
            )
            # 逐渐接近产品
            self.distance_prod = 3.5 - progress * (3.5 - self.target_distance_prod)
            # 用户距离保持在2.5左右，偶尔波动
            if random.random() < 0.3:  # 30%的概率出现较大距离
                self.distance_user = 2.5 + random.uniform(0.5, 4.5)
            else:
                self.distance_user = 2.5 + random.uniform(-0.5, 0.5)

            # 确保距离在合理范围内
            self.distance_user = max(0.5, min(7.0, self.distance_user))
            self.distance_prod = max(0.5, min(4.0, self.distance_prod))

        return {
            "task_id": self.task_id,
            "category_id": self.category_id,
            "status": self.status,
            "distance_user": round(self.distance_user, 2),
            "distance_prod": round(self.distance_prod, 2),
            "update_time": current_time.isoformat()
        }

    def stop_navigate(self):
        """停止导航"""
        # 如果已经到达，状态不变；否则设置为 stopped
        if self.status != "arrived":
            self.status = "stopped"

        # 返回当前状态信息
        current_time = datetime.datetime.now(datetime.timezone.utc)

        return {
            "task_id": self.task_id,
            "category_id": self.category_id,
            "status": self.status,
            "distance_user": round(self.distance_user, 2),
            "distance_prod": round(self.distance_prod, 2),
            "update_time": current_time.isoformat()
        }

@app.route('/api/navigation/start', methods=['GET'])
def start_navigation():
    """启动导航任务"""
    cid = request.args.get('cid')

    # 验证cid
    if cid not in VALID_CATEGORIES:
        return jsonify({
            "success": False,
            "message": f"Invalid cid: {cid}",
            "data": None
        }), 400

    # 创建新的导航任务
    simulator = NavigationSimulator(cid)
    initial_state = simulator.update_state()  # 第一次更新获取初始状态

    # 存储任务
    tasks[simulator.task_id] = simulator

    return jsonify({
        "success": True,
        "message": None,
        "data": initial_state
    })

@app.route('/api/navigation/state', methods=['GET'])
def get_navigation_state():
    """查询任务执行状态"""
    task = request.args.get('task')

    if not task:
        return jsonify({
            "success": False,
            "message": "Missing task parameter",
            "data": None
        }), 400

    if task not in tasks:
        return jsonify({
            "success": False,
            "message": f"Task not found: {task}",
            "data": None
        }), 404

    # 获取任务模拟器并更新状态
    simulator = tasks[task]
    current_state = simulator.update_state()

    # 如果任务已经完成，可以选择保留或删除任务数据
    # 这里我们保留数据以便后续查询
    if current_state["status"] == "arrived":
        # 可以在这里添加任务完成后的清理逻辑
        pass

    return jsonify({
        "success": True,
        "message": None,
        "data": current_state
    })

@app.route('/api/navigation/stop', methods=['GET'])
def stop_navigation():
    """停止指定的导航任务"""
    task = request.args.get('task')

    if not task:
        return jsonify({
            "success": False,
            "message": "Missing task parameter",
            "data": None
        }), 400

    if task not in tasks:
        return jsonify({
            "success": False,
            "message": f"Task not found: {task}",
            "data": None
        }), 404

    simulator = tasks[task]
    current_state = simulator.stop_navigate()

    return jsonify({
        "success": True,
        "message": None,
        "data": current_state
    })

@app.route('/api/navigation/tasks', methods=['GET'])
def list_tasks():
    """列出所有任务（用于调试）"""
    task_list = []
    for task_id, simulator in tasks.items():
        task_list.append({
            "task_id": task_id,
            "category_id": simulator.category_id,
            "query_count": simulator.query_count,
            "status": simulator.status
        })

    return jsonify({
        "success": True,
        "message": None,
        "data": task_list
    })

@app.route('/api/navigation/clear', methods=['POST'])
def clear_tasks():
    """清除所有任务（用于调试）"""
    tasks.clear()
    return jsonify({
        "success": True,
        "message": "All tasks cleared",
        "data": None
    })

@app.route('/api/bracelet/handover', methods=['GET'])
def bracelet_handover():
    """手环递送接口"""
    # 模拟处理时间
    time.sleep(random.uniform(1, 3))
    current_time = datetime.datetime.now(datetime.timezone.utc)
    return jsonify({
        "success": True,
        "message": "Bracelet handover successful",
        "data": {
            "update_time": current_time.isoformat()
        }
    })

@app.route('/api/bracelet/takeback', methods=['GET'])
def bracelet_takeback():
    """手环回收接口"""
    # 模拟处理时间
    time.sleep(random.uniform(1, 3))
    current_time = datetime.datetime.now(datetime.timezone.utc)
    return jsonify({
        "success": True,
        "message": "Bracelet takeback successful",
        "data": {
            "update_time": current_time.isoformat()
        }
    })

@app.route('/api/greeting/hello', methods=['GET'])
def greeting_hello():
    """打招呼接口"""
    # 模拟处理时间
    time.sleep(random.uniform(1, 3))
    current_time = datetime.datetime.now(datetime.timezone.utc)
    return jsonify({
        "success": True,
        "message": "Greeting hello successful",
        "data": {
            "update_time": current_time.isoformat()
        }
    })

@app.route('/api/greeting/bye', methods=['GET'])
def greeting_bye():
    """告别接口"""
    # 模拟处理时间
    time.sleep(random.uniform(1, 3))
    current_time = datetime.datetime.now(datetime.timezone.utc)
    return jsonify({
        "success": True,
        "message": "Greeting bye successful",
        "data": {
            "update_time": current_time.isoformat()
        }
    })

@app.route('/api/gesture/start', methods=['GET'])
def gesture_start():
    """开始做手势接口"""
    # 模拟处理时间
    time.sleep(random.uniform(1, 3))
    current_time = datetime.datetime.now(datetime.timezone.utc)
    return jsonify({
        "success": True,
        "message": "Gesture start successful",
        "data": {
            "update_time": current_time.isoformat()
        }
    })

@app.route('/api/gesture/stop', methods=['GET'])
def gesture_stop():
    """停止做手势接口"""
    # 模拟处理时间
    time.sleep(random.uniform(1, 3))
    current_time = datetime.datetime.now(datetime.timezone.utc)
    return jsonify({
        "success": True,
        "message": "Gesture stop successful",
        "data": {
            "update_time": current_time.isoformat()
        }
    })


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Navigation Simulator")
    parser.add_argument('--host', default='0.0.0.0', help='Host to run the server on')
    parser.add_argument('--port', default=5200, type=int, help='Port to run the server on')
    args = parser.parse_args()

    app.run(debug=True, host=args.host, port=args.port)
