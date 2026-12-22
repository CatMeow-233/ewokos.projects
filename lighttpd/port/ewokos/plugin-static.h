/*
 * plugin-static.h -- modules linked into the EwokOS static lighttpd.
 * Consumed twice by src/plugin.c under LIGHTTPD_STATIC (PLUGIN_INIT macro).
 * Keep in sync with MODS in the project Makefile.
 *
 * Not built: mod_rewrite/mod_redirect/mod_ssi (need PCRE),
 * mod_magnet (lua), mod_webdav (libxml2/sqlite), mod_authn_ldap/pam/gssapi,
 * mod_vhostdb_* backends, mod_maxminddb, mod_rrdtool (forks rrdtool).
 */

PLUGIN_INIT(mod_access)
PLUGIN_INIT(mod_accesslog)
PLUGIN_INIT(mod_ajp13)
PLUGIN_INIT(mod_alias)
PLUGIN_INIT(mod_auth)
PLUGIN_INIT(mod_authn_file)
PLUGIN_INIT(mod_cgi)
PLUGIN_INIT(mod_deflate)
PLUGIN_INIT(mod_dirlisting)
PLUGIN_INIT(mod_evhost)
PLUGIN_INIT(mod_expire)
PLUGIN_INIT(mod_extforward)
PLUGIN_INIT(mod_fastcgi)
PLUGIN_INIT(mod_indexfile)
PLUGIN_INIT(mod_proxy)
PLUGIN_INIT(mod_scgi)
PLUGIN_INIT(mod_setenv)
PLUGIN_INIT(mod_simple_vhost)
PLUGIN_INIT(mod_sockproxy)
PLUGIN_INIT(mod_staticfile)
PLUGIN_INIT(mod_status)
PLUGIN_INIT(mod_userdir)
PLUGIN_INIT(mod_wolfssl)
PLUGIN_INIT(mod_wstunnel)