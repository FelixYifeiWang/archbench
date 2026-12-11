# archbench-env:0.2, the image the grader and its tests run in: the task image (tasks/_shared/base.Dockerfile,
# tagged archbench-env:0.1) plus embree ray casting, sparse solvers and pytest.
#   docker build -t archbench-env:0.1 -f tasks/_shared/base.Dockerfile .
#   docker build -t archbench-env:0.2 -f infra/env-0.2.Dockerfile .
FROM archbench-env:0.1
RUN pip install --no-cache-dir rtree embreex scikit-image pyamg pytest
