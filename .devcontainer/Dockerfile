
# Using ROCm JAX image for ROCm support
# This image includes JAX with ROCm backend
FROM rocm/jax:latest as base

ARG DEBIAN_FRONTEND=noninteractive

# [Optional] Uncomment this section to install additional OS packages.
# RUN apt update &&  \
#     apt -y install --no-install-recommends <your-package-list-here>

# Do NOT modify UID from 1000
# vscode updates this UID to the user building the container
ARG USERNAME=developer
ARG USER_UID=1000
ARG USER_GID=$USER_UID

# A user 1000 is already present in the base image
# Create the user
# RUN groupadd --gid $USER_GID $USERNAME \
RUN if id -u ubuntu >/dev/null 2>&1; then \
    usermod -l $USERNAME -d /home/$USERNAME -m ubuntu && \
    groupmod -n $USERNAME ubuntu; \
    fi \
    && apt update \
    && apt install -y sudo \
    && echo $USERNAME ALL=\(root\) NOPASSWD:ALL > /etc/sudoers.d/$USERNAME \
    && chmod 0440 /etc/sudoers.d/$USERNAME

# # install pip packages with the requirements.txt file
# RUN python3 -m pip install --upgrade pip
# COPY .devcontainer/requirements.txt /tmp/requirements.txt
# RUN pip3 install -r /tmp/requirements.txt

RUN apt-get update \
    && apt-get install -y build-essential \
    && apt-get install -y wget curl less vim tmux git \
    && apt-get install -y bash-completion \
    && apt-get install -y unzip \
    && apt-get autoremove -y \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

USER $USERNAME
RUN echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.bashrc

# Allow container to stop. See: https://github.com/microsoft/vscode-remote-release/issues/3512#issuecomment-1267053890
# NOTE: May affect benchmarking
# CMD while sleep 120 && ps aux | egrep 'vscode.*[b]ootstrap-fork.*extensionHost.*' > /dev/null; do :; done
