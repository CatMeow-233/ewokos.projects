/* compat.c -- EwokOS glue for bash.
 *
 * The __wrap_ functions are interposed with ld --wrap (see the Makefile):
 * they adjust libc calls whose EwokOS behavior differs from what bash relies
 * on, without touching upstream or libc.  main() and the terminal setup
 * below do the same for the process entry point and the line discipline.
 */

#include <config.h>

#include <sys/types.h>
#include <sys/stat.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <termios.h>
#include <unistd.h>

#include <ewoksys/proc.h>
#include <procinfo.h>

int ewokos_printf_mb_cur_max;

/* cmain calls main (argc, argv) and hands the environment over through
   environ, while bash's main takes it as a third argument; shell.c is
   compiled with -Dmain=bash_main. */
extern char **environ;
extern int bash_main (int, char **, char **);

/* An EwokOS terminal starts in raw mode (tty_init: no ICANON, no ECHO).
   readline decides whether it echoes what it reads from the flag the
   terminal had when it saved the settings (prepare_terminal_settings:
   _rl_echoing_p = oldtio.c_lflag & ECHO), so a raw terminal leaves the shell
   showing nothing that is typed.  Hand bash the state a UNIX terminal has
   when a program starts -- canonical, echoing, CR->NL on input, NL->CRNL on
   output -- and put the original back when bash exits. */
static struct termios _ewokos_tio;
static int _ewokos_tio_saved;

static void
ewokos_tty_restore (void)
{
  if (_ewokos_tio_saved)
    tcsetattr (0, TCSANOW, &_ewokos_tio);
}

static void
ewokos_tty_cooked (void)
{
  struct termios tio;

  if (!isatty (0) || tcgetattr (0, &tio) != 0)
    return;

  _ewokos_tio = tio;
  _ewokos_tio_saved = 1;
  atexit (ewokos_tty_restore);

  tio.c_lflag |= ICANON | ECHO | ECHOE | ECHOK | ISIG;
  tio.c_iflag |= ICRNL;
  tio.c_oflag |= OPOST | ONLCR;
  tcsetattr (0, TCSANOW, &tio);
}

int
main (int argc, char **argv)
{
  ewokos_tty_cooked ();
  return bash_main (argc, argv, environ);
}

/* Single-byte stand-ins for the two helpers in lib/readline/mbutil.c that
   are compiled, but never called, without HANDLE_MULTIBYTE.  Weak, so a
   future libc implementation takes over. */
__attribute__((weak)) size_t
mbrtowc (wchar_t *pwc, const char *s, size_t n, mbstate_t *ps)
{
  if (s == 0)
    return 0;
  if (n == 0)
    return (size_t)-2;
  if (pwc)
    *pwc = (unsigned char)*s;
  return (*s != 0);
}

__attribute__((weak)) wint_t
towlower (wint_t wc)
{
  return (wc >= 'A' && wc <= 'Z') ? wc + ('a' - 'A') : wc;
}

/* execve: proc_exec_with_cmdline returns -1 without errno when the file is
   missing, and calls exit(-1) on anything that is not an ELF image.  bash
   needs ENOENT to report "command not found" and ENOEXEC to fall back to
   running the file as a script, so classify the file first. */
extern int __real_execve (const char *, char *const [], char *const []);

int
__wrap_execve (const char *path, char *const argv[], char *const envp[])
{
  struct stat st;
  unsigned char magic[4];
  ssize_t n;
  int fd, r;

  if (path == 0 || *path == 0)
    {
      errno = ENOENT;
      return -1;
    }
  if (stat (path, &st) != 0)
    {
      errno = ENOENT;
      return -1;
    }
  if (S_ISDIR (st.st_mode))
    {
      errno = EACCES;
      return -1;
    }
  fd = open (path, O_RDONLY);
  if (fd < 0)
    {
      errno = EACCES;
      return -1;
    }
  n = read (fd, magic, sizeof (magic));
  close (fd);
  if (n != (ssize_t)sizeof (magic) || memcmp (magic, "\177ELF", 4) != 0)
    {
      errno = ENOEXEC;
      return -1;
    }

  errno = 0;
  r = __real_execve (path, argv, envp);
  if (errno == 0)
    errno = ENOEXEC;
  return r;
}

/* getcwd: libc rejects buf == NULL; bash asks for an allocated result. */
extern char *__real_getcwd (char *, size_t);

char *
__wrap_getcwd (char *buf, size_t size)
{
  char *nbuf, *r;

  if (buf)
    return __real_getcwd (buf, size);
  if (size == 0)
    size = PATH_MAX;
  nbuf = malloc (size);
  if (nbuf == 0)
    return 0;
  r = __real_getcwd (nbuf, size);
  if (r == 0)
    free (nbuf);
  return r;
}

/* kill: the kernel has two signals, SYS_SIG_STOP (0) and SYS_SIG_KILL (1),
   and both end the target.  POSIX signal 0 sends nothing and only probes
   for the process -- `kill -0 pid' must not terminate it -- so answer the
   probe from the process table.  The kernel leaves the syscall result unset
   for an unknown pid or a refused sender, hence the lookup up front; what it
   does not deliver at all is refused with EINVAL. */
extern int __real_kill (int, int);

int
__wrap_kill (int pid, int sig)
{
  procinfo_t info;

  if (pid <= 0 || proc_info (pid, &info) != 0 || info.state == ZOMBIE)
    {
      errno = ESRCH;
      return -1;
    }
  if (sig == 0)
    return 0;
  if (sig != SIGKILL)
    {
      errno = EINVAL;
      return -1;
    }
  if (__real_kill (pid, sig) != 0)
    {
      errno = EPERM;
      return -1;
    }
  return 0;
}

/* tcgetattr: readline decides whether it echoes what it reads from the ECHO
   bit of the settings it saves (rltty.c prepare_terminal_settings:
   _rl_echoing_p = oldtio.c_lflag & ECHO) and then clears ECHO in the
   settings it installs, echoing by itself.  An EwokOS terminal starts raw,
   and a driver without termios support keeps reporting that raw default
   whatever tcsetattr asked for, so readline would read a line and show
   nothing of it.  Report ECHO as set; readline turns it off again for the
   duration of the line. */
extern int __real_tcgetattr (int, struct termios *);

int
__wrap_tcgetattr (int fd, struct termios *tio)
{
  int r = __real_tcgetattr (fd, tio);

  if (r == 0)
    tio->c_lflag |= ECHO;
  return r;
}
