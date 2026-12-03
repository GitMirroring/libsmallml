# Copyright (C) 2025-2026 axrien                                                
#                                                                               
# This program is free software: you can redistribute it and/or modify          
# it under the terms of the GNU Affero General Public License as published by   
# the Free Software Foundation, either version 3 of the License, or             
# (at your option) any later version.                                           
#                                                                               
# This program is distributed in the hope that it will be useful,               
# but WITHOUT ANY WARRANTY; without even the implied warranty of                
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the                 
# GNU Affero General Public License for more details.                           
#                                                                               
# You should have received a copy of the GNU Affero General Public License      
# along with this program.  If not, see <https://www.gnu.org/licenses/>. 

lib_LTLIBRARIES = libsmallml.la

libsmallml_la_SOURCES = \
    src/ops.cpp \
    src/param.cpp \
    src/linear.cpp \
    src/adam.cpp \
    src/gru.cpp \
    src/actor_critic.cpp \
    src/ppo.cpp

pkginclude_HEADERS = \
    src/libsmallml.hpp \
    src/matrix.hpp \
    src/ops.hpp \
    src/rng.hpp \
    src/param.hpp \
    src/linear.hpp \
    src/adam.hpp \
    src/gru.hpp \
    src/actor_critic.hpp \
    src/ppo.hpp

AM_CPPFLAGS = -I$(srcdir)/src
AM_CXXFLAGS = -std=c++26

libsmallml_la_LDFLAGS = -version-info 0:0:0
EXTRA_DIST = AGPL.3.0 FDL.1.3
