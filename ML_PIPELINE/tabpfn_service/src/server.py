"""Entry point: python -m src.server"""
import logging
import os
from concurrent import futures

import grpc

from src import tabpfn_service_pb2_grpc
from src.service import TabPFNServiceImpl

MAX_MESSAGE = 1024 * 1024 * 1024


def serve():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    port = os.environ.get("TABPFN_SERVICE_PORT", "50056")
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4), options=[
        ("grpc.max_send_message_length", MAX_MESSAGE),
        ("grpc.max_receive_message_length", MAX_MESSAGE),
        # TabPFN calls can run for a long time with no traffic; accept the client's keepalive pings
        ("grpc.keepalive_permit_without_calls", 1),
        ("grpc.http2.min_recv_ping_interval_without_data_ms", 30_000),
        ("grpc.http2.max_ping_strikes", 0),
    ])
    tabpfn_service_pb2_grpc.add_TabPFNServiceServicer_to_server(TabPFNServiceImpl(), server)
    server.add_insecure_port(f"[::]:{port}")
    server.start()
    logging.getLogger(__name__).info(f"TabPFN service listening on port {port}")
    server.wait_for_termination()


if __name__ == "__main__":
    serve()
