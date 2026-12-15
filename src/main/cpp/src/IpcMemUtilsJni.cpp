/*
 * Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "cudf_jni_apis.hpp"

#include <cudf/utilities/error.hpp>

#include <cuda_runtime_api.h>

#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <format>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

constexpr char const* IO_EXCEPTION_CLASS = "java/io/IOException";

/**
 * Fills {@code addr} for {@code path}. Returns false if the path is empty, contains a NUL or does
 * not fit in sun_path. An empty path would name a socket in the abstract namespace instead of a
 * file.
 */
bool to_sockaddr(std::string_view path, sockaddr_un& addr)
{
  addr            = sockaddr_un{};
  addr.sun_family = AF_UNIX;
  if (path.empty() || path.size() >= sizeof(addr.sun_path) ||
      std::ranges::find(path, '\0') != path.end()) {
    return false;
  }
  std::memcpy(addr.sun_path, path.data(), path.size());
  return true;
}

/** {@code addr} as the generic address type that connect and bind take. */
sockaddr const* as_sockaddr(sockaddr_un const& addr)
{
  return std::bit_cast<sockaddr const*>(&addr);
}

void throw_io(JNIEnv* env, std::string const& what, int err)
{
  // std::system_category().message is thread-safe; std::strerror is not required to be.
  std::string const msg =
    std::format("{} failed: {} (errno={})", what, std::system_category().message(err), err);
  cudf::jni::throw_java_exception(env, IO_EXCEPTION_CLASS, msg.c_str());
}

/** Owns a file descriptor and closes it when destroyed, unless release() handed it off. */
class unique_fd {
 public:
  explicit unique_fd(int fd) noexcept : fd_(fd) {}
  ~unique_fd() { reset(); }
  unique_fd(unique_fd const&)            = delete;
  unique_fd& operator=(unique_fd const&) = delete;
  unique_fd(unique_fd&& other) noexcept : fd_(other.release()) {}
  unique_fd& operator=(unique_fd&& other) noexcept
  {
    if (this != &other) {
      reset();
      fd_ = other.release();
    }
    return *this;
  }
  int get() const noexcept { return fd_; }
  /** Gives up ownership: the fd is returned and not closed. */
  int release() noexcept
  {
    int const fd = fd_;
    fd_          = -1;
    return fd;
  }

 private:
  void reset() noexcept
  {
    if (fd_ >= 0) { ::close(fd_); }
    fd_ = -1;
  }
  int fd_;
};

/**
 * Leaves a Java exception pending for {@code e}, which a function that makes no CUDA calls caught.
 * Those functions do not use JNI_CATCH: it handles any std::exception by calling cudaFree(0), which
 * makes a CUDA context current on the calling thread. A jni_exception means a Java exception is
 * already pending.
 */
void set_java_exception(JNIEnv* env, std::exception const& e)
{
  if (env->ExceptionCheck()) { return; }
  char const* class_name = dynamic_cast<std::bad_alloc const*>(&e) != nullptr
                             ? "java/lang/OutOfMemoryError"
                             : cudf::jni::CUDF_EXCEPTION_CLASS;
  jclass ex_class        = env->FindClass(class_name);
  if (ex_class != nullptr) { env->ThrowNew(ex_class, e.what()); }
}

/** Largest payload sendFd sends and acceptFd receives with an fd. */
constexpr int MAX_PAYLOAD = 4096;

/** Most fds sendFd sends in one message. */
constexpr size_t MAX_SEND_FDS = 1;

/** Most fds sendFdsForTest sends in one message, so tests can send more than a receiver takes. */
constexpr size_t MAX_TEST_SEND_FDS = 3;

/**
 * Removes {@code path} if it is a socket owned by this process's effective user, so a listener can
 * be created at the path. Whether a process is still listening on it is not checked. Does nothing
 * if nothing is at the path. Returns false, with a Java exception pending, if anything else is at
 * the path.
 */
bool remove_own_socket(JNIEnv* env, std::string const& path)
{
  struct stat st;
  if (::lstat(path.c_str(), &st) < 0) {
    if (errno == ENOENT) { return true; }
    throw_io(env, "lstat(" + path + ")", errno);
    return false;
  }
  if (!S_ISSOCK(st.st_mode) || st.st_uid != ::geteuid()) {
    cudf::jni::throw_java_exception(
      env,
      IO_EXCEPTION_CLASS,
      (path + " exists and is not a socket owned by this user; not removing it").c_str());
    return false;
  }
  if (::unlink(path.c_str()) < 0 && errno != ENOENT) {
    throw_io(env, "unlink(" + path + ")", errno);
    return false;
  }
  return true;
}

/**
 * Waits until {@code fd} is readable or {@code deadline} passes. A negative {@code timeout_ms}
 * waits without a limit and ignores {@code deadline}. The remaining time is computed again before
 * every poll, so a poll interrupted by a signal does not restart the full timeout. Returns false,
 * with a java.net.SocketTimeoutException or IOException pending, on timeout or error.
 */
bool wait_readable(JNIEnv* env,
                   int fd,
                   int timeout_ms,
                   std::chrono::steady_clock::time_point deadline,
                   char const* what)
{
  pollfd p{fd, POLLIN, 0};
  int rc;
  do {
    int wait_ms = -1;
    if (timeout_ms >= 0) {
      auto const left =
        std::chrono::ceil<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
      wait_ms = static_cast<int>(std::max<std::chrono::milliseconds::rep>(0, left.count()));
    }
    rc = ::poll(&p, 1, wait_ms);
  } while (rc < 0 && errno == EINTR);
  if (rc < 0) {
    throw_io(env, std::string("poll before ") + what, errno);
    return false;
  }
  if (rc == 0) {
    cudf::jni::throw_java_exception(
      env,
      "java/net/SocketTimeoutException",
      (std::string(what) + " timed out after " + std::to_string(timeout_ms) + " ms").c_str());
    return false;
  }
  return true;
}

/**
 * Connects to the listener at {@code j_path} and sends {@code j_payload} with {@code num_fds} fds
 * in one SCM_RIGHTS message, or with no control part when {@code num_fds} is 0. At most
 * {@code max_fds} fds are sent; {@code max_fds} must not exceed MAX_TEST_SEND_FDS, the size of the
 * control buffer. The fds are not closed. Returns false, with a Java exception pending, if an
 * argument is invalid or the connect or send fails.
 */
bool send_payload_and_fds(JNIEnv* env,
                          jstring j_path,
                          jbyteArray j_payload,
                          int const* fds,
                          size_t num_fds,
                          size_t max_fds)
{
  jsize const len = env->GetArrayLength(j_payload);
  if (len < 1 || len > MAX_PAYLOAD) {
    cudf::jni::throw_java_exception(
      env,
      "java/lang/IllegalArgumentException",
      ("payload must be 1 to " + std::to_string(MAX_PAYLOAD) + " bytes: " + std::to_string(len))
        .c_str());
    return false;
  }
  if (num_fds > max_fds) {
    cudf::jni::throw_java_exception(
      env,
      "java/lang/IllegalArgumentException",
      std::format("at most {} fds can be sent: {}", max_fds, num_fds).c_str());
    return false;
  }
  // Checked before connecting, so an invalid fd does not reach the listener as a failed connection.
  if (std::any_of(fds, fds + num_fds, [](int fd) { return fd < 0; })) {
    cudf::jni::throw_java_exception(
      env, "java/lang/IllegalArgumentException", "an fd to send is negative");
    return false;
  }
  std::string const path = cudf::jni::native_jstring(env, j_path);
  sockaddr_un dest;
  if (!to_sockaddr(path, dest)) {
    cudf::jni::throw_java_exception(
      env,
      "java/lang/IllegalArgumentException",
      ("socket path is empty, contains a NUL or is too long: " + path).c_str());
    return false;
  }
  std::array<jbyte, MAX_PAYLOAD> payload;
  env->GetByteArrayRegion(j_payload, 0, len, payload.data());

  iovec iov{payload.data(), static_cast<size_t>(len)};
  msghdr msg{};
  msg.msg_iov    = &iov;
  msg.msg_iovlen = 1;
  alignas(cmsghdr) std::array<char, CMSG_SPACE(MAX_TEST_SEND_FDS * sizeof(int))> ctrl{};
  if (num_fds > 0) {
    msg.msg_control    = ctrl.data();
    msg.msg_controllen = CMSG_SPACE(num_fds * sizeof(int));
    cmsghdr* c         = CMSG_FIRSTHDR(&msg);
    c->cmsg_level      = SOL_SOCKET;
    c->cmsg_type       = SCM_RIGHTS;
    c->cmsg_len        = CMSG_LEN(num_fds * sizeof(int));
    std::memcpy(CMSG_DATA(c), fds, num_fds * sizeof(int));
  }

  unique_fd const sock(::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0));
  if (sock.get() < 0) {
    throw_io(env, "socket(AF_UNIX, SOCK_SEQPACKET)", errno);
    return false;
  }
  int rc;
  do {
    rc = ::connect(sock.get(), as_sockaddr(dest), sizeof(dest));
  } while (rc < 0 && errno == EINTR);
  if (rc < 0) {
    throw_io(env, "connect(" + path + ")", errno);
    return false;
  }

  ssize_t n;
  do {
    n = ::sendmsg(sock.get(), &msg, MSG_NOSIGNAL);
  } while (n < 0 && errno == EINTR);
  if (n < 0) {
    throw_io(env, "sendmsg(" + path + ")", errno);
    return false;
  }
  // A SOCK_SEQPACKET message is sent whole or not at all; a short count would be a kernel error.
  if (n != len) {
    cudf::jni::throw_java_exception(
      env,
      IO_EXCEPTION_CLASS,
      std::format("sendmsg({}) sent {} of {} bytes", path, n, len).c_str());
    return false;
  }
  return true;
}

/**
 * Accepts one connection on the non-blocking {@code listen_fd} before {@code deadline}, or without
 * a limit if {@code timeout_ms} is negative. Another thread may accept the connection a wait
 * reported, so the wait repeats until this thread accepts one. The connection is non-blocking.
 * Returns -1, with a Java exception pending, on timeout or error.
 */
int accept_before(JNIEnv* env,
                  int listen_fd,
                  int timeout_ms,
                  std::chrono::steady_clock::time_point deadline)
{
  int conn;
  do {
    if (!wait_readable(env, listen_fd, timeout_ms, deadline, "accept")) { return -1; }
    conn = ::accept4(listen_fd, nullptr, nullptr, SOCK_CLOEXEC | SOCK_NONBLOCK);
  } while (conn < 0 &&
           (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK || errno == ECONNABORTED));
  if (conn < 0) { throw_io(env, "accept", errno); }
  return conn;
}

/**
 * Returns the first fd in the SCM_RIGHTS parts of {@code msg}, or -1 if there is none, and closes
 * every other one. Sets {@code n_fds} to the number of fds the message carried.
 */
int take_first_fd(msghdr& msg, int& n_fds)
{
  int fd = -1;
  n_fds  = 0;
  for (cmsghdr* c = CMSG_FIRSTHDR(&msg); c != nullptr; c = CMSG_NXTHDR(&msg, c)) {
    if (c->cmsg_level != SOL_SOCKET || c->cmsg_type != SCM_RIGHTS) { continue; }
    if (c->cmsg_len < CMSG_LEN(0)) { continue; }
    size_t const count = (c->cmsg_len - CMSG_LEN(0)) / sizeof(int);
    for (size_t i = 0; i < count; ++i) {
      int f;
      std::memcpy(&f, CMSG_DATA(c) + i * sizeof(int), sizeof(f));
      if (fd < 0) {
        fd = f;
      } else {
        ::close(f);
      }
      ++n_fds;
    }
  }
  return fd;
}

/**
 * Waits, as accept_before does, for one message on the non-blocking {@code conn} and receives
 * it: its payload into {@code payload} and its length into {@code len}.
 * Returns the one fd the message carried. Returns -1, with a Java exception pending and no received
 * fd left open, on timeout, if the receive fails, if the peer closed the connection, or if the
 * message does not carry exactly one fd and a payload that fits.
 */
int receive_one_fd(JNIEnv* env,
                   int conn,
                   int timeout_ms,
                   std::chrono::steady_clock::time_point deadline,
                   std::span<jbyte> payload,
                   ssize_t& len)
{
  iovec iov{payload.data(), payload.size()};
  alignas(cmsghdr) std::array<char, CMSG_SPACE(sizeof(int))> ctrl{};
  msghdr msg{};
  msg.msg_iov        = &iov;
  msg.msg_iovlen     = 1;
  msg.msg_control    = ctrl.data();
  msg.msg_controllen = ctrl.size();
  // conn is non-blocking: a wait that reports it readable is followed by a recvmsg that cannot
  // block, and the wait repeats if that recvmsg finds nothing.
  do {
    if (!wait_readable(env, conn, timeout_ms, deadline, "recvmsg")) { return -1; }
    len = ::recvmsg(conn, &msg, MSG_CMSG_CLOEXEC);
  } while (len < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK));
  if (len < 0) {
    throw_io(env, "recvmsg", errno);
    return -1;
  }

  // Every fd the kernel installed is ours to close unless exactly one is handed to the caller.
  int n_fds;
  int const fd        = take_first_fd(msg, n_fds);
  char const* problem = nullptr;
  if (len == 0) {
    problem = "the peer closed the connection without a message";
  } else if (n_fds > 1) {
    problem = "the message carried more than one fd";
  } else if ((msg.msg_flags & MSG_CTRUNC) != 0) {
    // Also set when this process is at its fd limit and the kernel installed none.
    problem = "control message truncated: more than one fd, or this process is at its fd limit";
  } else if ((msg.msg_flags & MSG_TRUNC) != 0) {
    problem = "payload longer than the maximum";
  } else if (fd < 0) {
    problem = "the message carried no SCM_RIGHTS fd";
  }
  if (problem != nullptr) {
    if (fd >= 0) { ::close(fd); }
    cudf::jni::throw_java_exception(env, IO_EXCEPTION_CLASS, problem);
    return -1;
  }
  return fd;
}

/**
 * Whether cudaMemPoolGetAttribute writes {@code attr} as a 64-bit value. The other attributes are
 * written as an int, which would fill only half of the cuuint64_t result.
 */
bool is_64_bit_pool_attr(jint attr)
{
  switch (attr) {
    case cudaMemPoolAttrReleaseThreshold:
    case cudaMemPoolAttrReservedMemCurrent:
    case cudaMemPoolAttrReservedMemHigh:
    case cudaMemPoolAttrUsedMemCurrent:
    case cudaMemPoolAttrUsedMemHigh: return true;
    default: return false;
  }
}

}  // namespace

extern "C" {

// ---- File descriptor passing: AF_UNIX SOCK_SEQPACKET, sendmsg/recvmsg with SCM_RIGHTS ----

JNIEXPORT jlongArray JNICALL Java_com_nvidia_spark_rapids_jni_IpcMemUtils_listenFdReceiver0(
  JNIEnv* env, jclass, jstring j_path, jint j_backlog)
{
  JNI_NULL_CHECK(env, j_path, "path is null", nullptr);
  // listen(2) takes the backlog as unsigned, so a negative one would become the system maximum.
  JNI_ARG_CHECK(env, j_backlog > 0, "backlog must be positive", nullptr);
  try {
    std::string const path = cudf::jni::native_jstring(env, j_path);
    sockaddr_un addr;
    if (!to_sockaddr(path, addr)) {
      cudf::jni::throw_java_exception(
        env,
        "java/lang/IllegalArgumentException",
        ("socket path is empty, contains a NUL or is too long: " + path).c_str());
      return nullptr;
    }
    if (!remove_own_socket(env, path)) { return nullptr; }
    // Non-blocking, so an accept for a connection another thread took does not block.
    unique_fd sock(::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0));
    if (sock.get() < 0) {
      throw_io(env, "socket(AF_UNIX, SOCK_SEQPACKET)", errno);
      return nullptr;
    }
    if (::bind(sock.get(), as_sockaddr(addr), sizeof(addr)) < 0) {
      throw_io(env, "bind(" + path + ")", errno);
      return nullptr;
    }
    // The socket file this listener created, so closeFdReceiver removes only this file and not
    // one a later listener created at the same path.
    struct stat st;
    if (::lstat(path.c_str(), &st) < 0) {
      int const err = errno;
      ::unlink(path.c_str());
      throw_io(env, "lstat(" + path + ")", err);
      return nullptr;
    }
    if (::listen(sock.get(), static_cast<int>(j_backlog)) < 0) {
      int const err = errno;
      ::unlink(path.c_str());
      throw_io(env, "listen(" + path + ")", err);
      return nullptr;
    }
    jlongArray out = env->NewLongArray(3);
    if (out == nullptr) {
      ::unlink(path.c_str());
      return nullptr;
    }
    jlong vals[3] = {static_cast<jlong>(sock.release()),
                     static_cast<jlong>(st.st_dev),
                     static_cast<jlong>(st.st_ino)};
    env->SetLongArrayRegion(out, 0, 3, vals);
    return out;
  } catch (std::exception const& e) {
    set_java_exception(env, e);
    return nullptr;
  }
}

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_jni_IpcMemUtils_closeFdReceiver0(
  JNIEnv* env, jclass, jint j_listen_fd, jstring j_path, jlong j_dev, jlong j_ino)
{
  // The listening socket is closed on every return, after the socket file is handled.
  unique_fd const listen_fd(static_cast<int>(j_listen_fd));
  // close alone does not reliably wake a thread blocked in poll on this socket; shutdown does.
  ::shutdown(listen_fd.get(), SHUT_RDWR);
  JNI_NULL_CHECK(env, j_path, "path is null", );
  try {
    std::string const path = cudf::jni::native_jstring(env, j_path);
    // Remove the socket file only if it is still the one this listener created; another listener
    // may have replaced it since. This runs before the socket is closed: the bound socket keeps
    // its file's inode allocated, so no other file at the path can have the recorded inode
    // number. A file replaced between this lstat and the unlink is still removed.
    struct stat st;
    if (::lstat(path.c_str(), &st) < 0) {
      if (errno != ENOENT) { throw_io(env, "lstat(" + path + ")", errno); }
      return;
    }
    if (!S_ISSOCK(st.st_mode) || static_cast<jlong>(st.st_dev) != j_dev ||
        static_cast<jlong>(st.st_ino) != j_ino) {
      return;
    }
    if (::unlink(path.c_str()) < 0 && errno != ENOENT) {
      throw_io(env, "unlink(" + path + ")", errno);
    }
  } catch (std::exception const& e) {
    set_java_exception(env, e);
  }
}

JNIEXPORT jobject JNICALL Java_com_nvidia_spark_rapids_jni_IpcMemUtils_acceptFd(JNIEnv* env,
                                                                                jclass,
                                                                                jint j_listen_fd,
                                                                                jint j_timeout_ms)
{
  try {
    auto const listen_fd = static_cast<int>(j_listen_fd);
    auto const timeout   = static_cast<int>(j_timeout_ms);
    // One deadline for the whole call: the wait for a connection and the wait for its message.
    auto const deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(timeout, 0));
    int const accepted = accept_before(env, listen_fd, timeout, deadline);
    if (accepted < 0) { return nullptr; }

    // The connection is closed whatever the outcome. Only the received fd outlives this call.
    unique_fd const conn(accepted);

    ucred cred{};
    socklen_t cred_len = sizeof(cred);
    if (::getsockopt(conn.get(), SOL_SOCKET, SO_PEERCRED, &cred, &cred_len) < 0) {
      throw_io(env, "getsockopt(SO_PEERCRED)", errno);
      return nullptr;
    }

    std::array<jbyte, MAX_PAYLOAD> payload;
    ssize_t n;
    int const fd = receive_one_fd(env, conn.get(), timeout, deadline, payload, n);
    if (fd < 0) { return nullptr; }

    jbyteArray out_payload = env->NewByteArray(static_cast<jsize>(n));
    if (out_payload == nullptr) {
      ::close(fd);
      return nullptr;
    }
    env->SetByteArrayRegion(out_payload, 0, static_cast<jsize>(n), payload.data());
    jclass received_class = env->FindClass("com/nvidia/spark/rapids/jni/IpcMemUtils$ReceivedFd");
    jmethodID ctor =
      received_class == nullptr ? nullptr : env->GetMethodID(received_class, "<init>", "(I[BIII)V");
    jobject received = ctor == nullptr ? nullptr
                                       : env->NewObject(received_class,
                                                        ctor,
                                                        static_cast<jint>(fd),
                                                        out_payload,
                                                        static_cast<jint>(cred.pid),
                                                        static_cast<jint>(cred.uid),
                                                        static_cast<jint>(cred.gid));
    // A Java exception is pending when any of these failed; the fd has no owner then.
    if (received == nullptr) { ::close(fd); }
    return received;
  } catch (std::exception const& e) {
    set_java_exception(env, e);
    return nullptr;
  }
}

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_jni_IpcMemUtils_sendFd(
  JNIEnv* env, jclass, jstring j_path, jbyteArray j_payload, jint j_fd)
{
  JNI_NULL_CHECK(env, j_path, "path is null", );
  JNI_NULL_CHECK(env, j_payload, "payload is null", );
  try {
    // fd is not closed: the caller owns it whether or not the send succeeds.
    auto const fd = static_cast<int>(j_fd);
    send_payload_and_fds(env, j_path, j_payload, &fd, 1, MAX_SEND_FDS);
  } catch (std::exception const& e) {
    set_java_exception(env, e);
  }
}

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_jni_IpcMemUtils_sendFdsForTest(
  JNIEnv* env, jclass, jstring j_path, jbyteArray j_payload, jintArray j_fds)
{
  JNI_NULL_CHECK(env, j_path, "path is null", );
  JNI_NULL_CHECK(env, j_payload, "payload is null", );
  JNI_NULL_CHECK(env, j_fds, "fds is null", );
  try {
    std::vector<int> fds(env->GetArrayLength(j_fds));
    if (!fds.empty()) {
      env->GetIntArrayRegion(j_fds, 0, static_cast<jsize>(fds.size()), fds.data());
    }
    send_payload_and_fds(env, j_path, j_payload, fds.data(), fds.size(), MAX_TEST_SEND_FDS);
  } catch (std::exception const& e) {
    set_java_exception(env, e);
  }
}

JNIEXPORT jint JNICALL Java_com_nvidia_spark_rapids_jni_IpcMemUtils_connectForTest(JNIEnv* env,
                                                                                   jclass,
                                                                                   jstring j_path)
{
  JNI_NULL_CHECK(env, j_path, "path is null", -1);
  try {
    std::string const path = cudf::jni::native_jstring(env, j_path);
    sockaddr_un dest;
    if (!to_sockaddr(path, dest)) {
      cudf::jni::throw_java_exception(
        env,
        "java/lang/IllegalArgumentException",
        ("socket path is empty, contains a NUL or is too long: " + path).c_str());
      return -1;
    }
    unique_fd sock(::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0));
    if (sock.get() < 0) {
      throw_io(env, "socket(AF_UNIX, SOCK_SEQPACKET)", errno);
      return -1;
    }
    int rc;
    do {
      rc = ::connect(sock.get(), as_sockaddr(dest), sizeof(dest));
    } while (rc < 0 && errno == EINTR);
    if (rc < 0) {
      throw_io(env, "connect(" + path + ")", errno);
      return -1;
    }
    return static_cast<jint>(sock.release());
  } catch (std::exception const& e) {
    set_java_exception(env, e);
    return -1;
  }
}

JNIEXPORT void JNICALL Java_com_nvidia_spark_rapids_jni_IpcMemUtils_closeFd(JNIEnv* env,
                                                                            jclass,
                                                                            jint j_fd)
{
  try {
    // Not retried on EINTR: Linux releases the fd before close returns, even with EINTR.
    if (::close(static_cast<int>(j_fd)) < 0 && errno != EINTR) {
      throw_io(env, "close(" + std::to_string(j_fd) + ")", errno);
    }
  } catch (std::exception const& e) {
    set_java_exception(env, e);
  }
}

JNIEXPORT jlong JNICALL
Java_com_nvidia_spark_rapids_jni_IpcMemUtils_currentCudaContextForTest(JNIEnv* env, jclass)
{
  JNI_TRY
  {
    // The driver API is not linked, so cuCtxGetCurrent is looked up through the runtime.
    using ctx_get_current_t = int (*)(void**);
    void* fn                = nullptr;
    cudaDriverEntryPointQueryResult found{};
    CUDF_CUDA_TRY(
      cudaGetDriverEntryPointByVersion("cuCtxGetCurrent", &fn, 12000, cudaEnableDefault, &found));
    if (fn == nullptr || found != cudaDriverEntryPointSuccess) {
      cudf::jni::throw_java_exception(
        env, "java/lang/IllegalStateException", "cuCtxGetCurrent not found");
    }
    void* ctx = nullptr;
    if (std::bit_cast<ctx_get_current_t>(fn)(&ctx) != 0) {
      cudf::jni::throw_java_exception(
        env, "java/lang/IllegalStateException", "cuCtxGetCurrent failed");
    }
    return std::bit_cast<jlong>(ctx);
  }
  JNI_CATCH(env, 0);
}

// ---- Attributes ----

JNIEXPORT jlong JNICALL Java_com_nvidia_spark_rapids_jni_IpcMemUtils_getMemPoolAttribute(
  JNIEnv* env, jclass, jlong j_pool, jint j_attr)
{
  JNI_ARG_CHECK(env, j_pool != 0, "memPoolHandle is 0", 0);
  if (!is_64_bit_pool_attr(j_attr)) {
    JNI_THROW_NEW(
      env, cudf::jni::ILLEGAL_ARG_EXCEPTION_CLASS, "not a 64-bit mem pool attribute", 0);
  }
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    cuuint64_t value = 0;
    CUDF_CUDA_TRY(cudaMemPoolGetAttribute(
      std::bit_cast<cudaMemPool_t>(j_pool), static_cast<cudaMemPoolAttr>(j_attr), &value));
    return static_cast<jlong>(value);
  }
  JNI_CATCH(env, 0);
}

JNIEXPORT jlongArray JNICALL
Java_com_nvidia_spark_rapids_jni_IpcMemUtils_pointerAttributes(JNIEnv* env, jclass, jlong j_ptr)
{
  JNI_TRY
  {
    cudf::jni::auto_set_device(env);
    cudaPointerAttributes attr{};
    cudaError_t rc = cudaPointerGetAttributes(&attr, std::bit_cast<void const*>(j_ptr));
    if (rc != cudaSuccess) {
      cudaGetLastError();
      // Not the zeroed fields, which would read as unregistered memory on device 0.
      attr.type   = cudaMemoryTypeUnregistered;
      attr.device = cudaInvalidDeviceId;
    }
    jlong vals[3] = {
      static_cast<jlong>(rc), static_cast<jlong>(attr.type), static_cast<jlong>(attr.device)};
    jlongArray out = env->NewLongArray(3);
    if (out == nullptr) { return nullptr; }
    env->SetLongArrayRegion(out, 0, 3, vals);
    return out;
  }
  JNI_CATCH(env, nullptr);
}

}  // extern "C"
