FROM python:3.12-slim
COPY *.whl /tmp/
RUN pip install --no-cache-dir /tmp/*.whl && rm /tmp/*.whl
COPY envs/ /hud/
ARG FIXTURE
ENV FIXTURE=${FIXTURE}
EXPOSE 8765
CMD ["sh", "-c", "exec python -m hud.environment \"/hud/$FIXTURE.py\" --host 0.0.0.0 --port 8765"]
