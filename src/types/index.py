class Vehicle:
    def __init__(self, vehicle_id, lane_number, frame_count, timestamp):
        self.vehicle_id = vehicle_id
        self.lane_number = lane_number
        self.frame_count = frame_count
        self.timestamp = timestamp

class Lane:
    def __init__(self, lane_number, vehicle_count=0):
        self.lane_number = lane_number
        self.vehicle_count = vehicle_count

    def increment_count(self):
        self.vehicle_count += 1

    def get_count(self):
        return self.vehicle_count