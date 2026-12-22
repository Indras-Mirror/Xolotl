// src/platform/shared_memory.cpp - cross-process kernel-backed shared memory region.
#include "basalt/platform/shared_memory.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <thread>

#if defined(_WIN32)
#include "basalt/platform/win.hpp"
#else
#include <cerrno>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <unistd.h>
#endif

namespace basalt::platform {
namespace {

#if !defined(_WIN32)
int create_memfd(const char* name) {
#if defined(__linux__) && defined(SYS_memfd_create)
    return (int) syscall(SYS_memfd_create, name, (unsigned) 0x0001u /* MFD_CLOEXEC */);
#else
    (void) name;
    errno = ENOSYS;
    return -1;
#endif
}

socklen_t make_abstract_addr(const std::string& key, sockaddr_un& addr) {
    std::memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    const size_t n = std::min(key.size(), sizeof(addr.sun_path) - 2);
    addr.sun_path[0] = '\0';
    std::memcpy(addr.sun_path + 1, key.data(), n);
    return (socklen_t) (offsetof(sockaddr_un, sun_path) + 1 + n);
}

bool send_fd(int sock, int fd) {
    char tag = 'M';
    iovec iov{&tag, 1};
    alignas(cmsghdr) char cbuf[CMSG_SPACE(sizeof(int))] = {};
    msghdr msg{};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cbuf;
    msg.msg_controllen = sizeof(cbuf);
    cmsghdr* cmsg = CMSG_FIRSTHDR(&msg);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type = SCM_RIGHTS;
    cmsg->cmsg_len = CMSG_LEN(sizeof(int));
    std::memcpy(CMSG_DATA(cmsg), &fd, sizeof(int));
    return sendmsg(sock, &msg, MSG_NOSIGNAL) == 1;
}

int recv_fd(int sock) {
    char tag = 0;
    iovec iov{&tag, 1};
    alignas(cmsghdr) char cbuf[CMSG_SPACE(sizeof(int))] = {};
    msghdr msg{};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cbuf;
    msg.msg_controllen = sizeof(cbuf);
    const ssize_t n = recvmsg(sock, &msg, 0);
    if (n <= 0) return -1;
    for (cmsghdr* cmsg = CMSG_FIRSTHDR(&msg); cmsg != nullptr; cmsg = CMSG_NXTHDR(&msg, cmsg)) {
        if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS &&
            cmsg->cmsg_len >= CMSG_LEN(sizeof(int))) {
            int fd = -1;
            std::memcpy(&fd, CMSG_DATA(cmsg), sizeof(int));
            return fd;
        }
    }
    return -1;
}
#endif

}  // namespace

struct SharedMemoryRegion::Impl {
#if defined(_WIN32)
    HANDLE mapping = nullptr;
#else
    int memfd = -1;
    int listen_fd = -1;
    int wake_pipe[2] = {-1, -1};
    std::thread server_thread;
#endif
};

SharedMemoryRegion::~SharedMemoryRegion() { close(); }

void SharedMemoryRegion::close() {
    if (!impl_) return;
#if defined(_WIN32)
    if (base_ != nullptr) {
        UnmapViewOfFile(base_);
        base_ = nullptr;
    }
    if (impl_->mapping != nullptr) {
        CloseHandle(impl_->mapping);
        impl_->mapping = nullptr;
    }
#else
    if (impl_->wake_pipe[1] >= 0) {
        const char b = 1;
        if (write(impl_->wake_pipe[1], &b, 1) < 0) {}
    }
    if (impl_->server_thread.joinable()) impl_->server_thread.join();
    if (impl_->listen_fd >= 0) { ::close(impl_->listen_fd); impl_->listen_fd = -1; }
    if (impl_->wake_pipe[0] >= 0) { ::close(impl_->wake_pipe[0]); impl_->wake_pipe[0] = -1; }
    if (impl_->wake_pipe[1] >= 0) { ::close(impl_->wake_pipe[1]); impl_->wake_pipe[1] = -1; }
    if (base_ != nullptr) {
        munmap(base_, (size_t) total_bytes_);
        base_ = nullptr;
    }
    if (impl_->memfd >= 0) { ::close(impl_->memfd); impl_->memfd = -1; }
#endif
    total_bytes_ = 0;
    is_owner_ = false;
    impl_.reset();
}

uint64_t SharedMemoryRegion::header_alignment() {
#if defined(_WIN32)
    return 64ull << 10;   // MapViewOfFile allocation granularity
#else
    return 2ull << 20;    // 2 MiB so payload stays 2 MiB-aligned for THP
#endif
}

uint64_t SharedMemoryRegion::current_pid() {
#if defined(_WIN32)
    return (uint64_t) GetCurrentProcessId();
#else
    return (uint64_t) getpid();
#endif
}

bool SharedMemoryRegion::pid_alive(uint64_t pid) {
    if (pid == 0) return false;
#if defined(_WIN32)
    HANDLE h = OpenProcess(SYNCHRONIZE, FALSE, (DWORD) pid);
    if (h == nullptr) return GetLastError() == ERROR_ACCESS_DENIED;
    const DWORD w = WaitForSingleObject(h, 0);
    CloseHandle(h);
    return w == WAIT_TIMEOUT;
#else
    if ((pid_t) pid == getpid()) return true;
    return kill((pid_t) pid, 0) == 0 || errno != ESRCH;
#endif
}

std::unique_ptr<SharedMemoryRegion> SharedMemoryRegion::open_or_attach(const std::string& key, uint64_t total_bytes) {
    if (key.empty() || total_bytes == 0) return nullptr;
    auto reg = std::unique_ptr<SharedMemoryRegion>(new SharedMemoryRegion());
    reg->impl_ = std::make_unique<Impl>();

#if defined(_WIN32)
    const std::wstring wname = L"Local\\" + std::wstring(key.begin(), key.end());
    const DWORD hi = (DWORD) (total_bytes >> 32);
    const DWORD lo = (DWORD) (total_bytes & 0xffffffffu);
    HANDLE h = CreateFileMappingW(INVALID_HANDLE_VALUE, nullptr, PAGE_READWRITE, hi, lo, wname.c_str());
    if (h == nullptr) return nullptr;
    const bool existed = (GetLastError() == ERROR_ALREADY_EXISTS);
    void* base = MapViewOfFile(h, FILE_MAP_ALL_ACCESS, 0, 0, (SIZE_T) total_bytes);
    if (base == nullptr) {
        CloseHandle(h);
        return nullptr;
    }
    reg->impl_->mapping = h;
    reg->base_ = base;
    reg->total_bytes_ = total_bytes;
    reg->is_owner_ = !existed;
    return reg;
#else
    int sock = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (sock < 0) return nullptr;
    sockaddr_un addr{};
    const socklen_t alen = make_abstract_addr(key, addr);
    if (bind(sock, reinterpret_cast<sockaddr*>(&addr), alen) == 0) {
        int mfd = create_memfd("basalt-ram-table");
        if (mfd >= 0 && ftruncate(mfd, (off_t) total_bytes) == 0) {
            void* base = mmap(nullptr, (size_t) total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
            if (base != MAP_FAILED && listen(sock, 16) == 0 && pipe(reg->impl_->wake_pipe) == 0) {
                fcntl(reg->impl_->wake_pipe[0], F_SETFD, FD_CLOEXEC);
                fcntl(reg->impl_->wake_pipe[1], F_SETFD, FD_CLOEXEC);
                reg->impl_->memfd = mfd;
                reg->impl_->listen_fd = sock;
                reg->base_ = base;
                reg->total_bytes_ = total_bytes;
                reg->is_owner_ = true;
                const int lfd = reg->impl_->listen_fd;
                const int wfd = reg->impl_->wake_pipe[0];
                const int sfd = reg->impl_->memfd;
                reg->impl_->server_thread = std::thread([lfd, wfd, sfd] {
                    pollfd pfds[2] = {{lfd, POLLIN, 0}, {wfd, POLLIN, 0}};
                    while (true) {
                        const int r = poll(pfds, 2, -1);
                        if (r < 0) {
                            if (errno == EINTR) continue;
                            break;
                        }
                        if (pfds[1].revents & (POLLIN | POLLHUP | POLLERR)) break;
                        if (pfds[0].revents & POLLIN) {
                            const int cfd = accept(lfd, nullptr, nullptr);
                            if (cfd >= 0) {
                                (void) send_fd(cfd, sfd);
                                ::close(cfd);
                            }
                        }
                    }
                });
                return reg;
            }
            if (base != MAP_FAILED) munmap(base, (size_t) total_bytes);
        }
        if (mfd >= 0) ::close(mfd);
        ::close(sock);
        return nullptr;
    }

    if (errno == EADDRINUSE) {
        bool connected = false;
        for (int attempt = 0; attempt < 50; ++attempt) {
            if (connect(sock, reinterpret_cast<sockaddr*>(&addr), alen) == 0) {
                connected = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if (connected) {
            int mfd = recv_fd(sock);
            if (mfd >= 0) {
                void* base = mmap(nullptr, (size_t) total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED, mfd, 0);
                if (base != MAP_FAILED) {
                    reg->impl_->memfd = mfd;
                    reg->base_ = base;
                    reg->total_bytes_ = total_bytes;
                    reg->is_owner_ = false;
                    ::close(sock);
                    return reg;
                }
                ::close(mfd);
            }
        }
    }
    ::close(sock);
    return nullptr;
#endif
}

}  // namespace basalt::platform
