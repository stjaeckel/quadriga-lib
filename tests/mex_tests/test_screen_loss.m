% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_screen_loss
% MEX interface test for quadriga_lib.screen_loss.
% Scope: argument and output handling, optional path type, error paths.
% Physics validation lives in the Catch2 suite (test_screen_loss.cpp).

rx = [ 10; -3; 1.5 ];
tx = [ 0; 0; 25 ];
az = 0.7;
el = 0.25;
u = [ cos(el) * cos(az); cos(el) * sin(az); sin(el) ];
fc = [ 3.5e9; 28e9 ];

%% A human 2 m from the UT, centred on the ray: 3.5 and 9.5 dB (NumPy evaluation)
L = quadriga_lib.screen_loss( fc, tx, rx, az, el, rx + 2 * u, [ 0.3; 1.7 ] );
assertEqual( size(L), [ 1, 2 ] );
assertElementsAlmostEqual( L, [ 3.5, 9.5 ], 'absolute', 0.05 );
assertEqual( quadriga_lib.screen_loss( fc', tx', rx', az, el, rx + 2 * u, [ 0.3; 1.7 ], 2 ), L );
assertEqual( quadriga_lib.screen_loss( fc, tx, rx, az, el, ( rx + 2 * u )', [ 0.3, 1.7 ] ), L );     % one screen as rows

%% Several rays along the direction of the Tx, a screen beyond it: LOS ends at the Tx, NLOS not limited; no screens
d = tx - rx;
azl = atan2( d(2), d(1) );
ell = asin( d(3) / norm( d ) );
L2 = quadriga_lib.screen_loss( fc, tx, rx, [ azl; azl ], [ ell; ell ], rx + 40 / norm( d ) * d, [ 0.3; 1.7 ], uint32( [ 0; 2 ] ) );
assertEqual( size(L2), [ 2, 2 ] );
assertEqual( L2(1, :), [ 0, 0 ] );
assertTrue( all( L2(2, :) > 0 ) );
assertEqual( quadriga_lib.screen_loss( fc, tx, rx, az, el, zeros(3, 0), zeros(2, 0) ), [ 0, 0 ] );

%% Last-bounce scatterer 1.5 m from the UT: a screen at 2 m lies beyond it
assertEqual( quadriga_lib.screen_loss( fc, tx, rx, az, el, rx + 2 * u, [ 0.3; 1.7 ], [], rx + 1.5 * u ), [ 0, 0 ] );
assertEqual( quadriga_lib.screen_loss( fc, tx, rx, az, el, rx + 2 * u, [ 0.3; 1.7 ], 0, rx + 1.5 * u ), ...
    quadriga_lib.screen_loss( fc, tx, rx, az, el, rx + 2 * u, [ 0.3; 1.7 ], 0 ) );

%% Errors
assert_throws( @() quadriga_lib.screen_loss( fc, tx, rx, az, el, rx ), 'Wrong number of input arguments.' );
assert_throws( @() quadriga_lib.screen_loss( fc, tx, rx, az, el, rx, [ 1; 1 ], [], rx, 1 ), 'Wrong number of input arguments.' );
assert_throws( @() quadriga_lib.screen_loss( fc, tx, rx, az, el, rx, [ 1; 1 ], [], [ rx, rx ] ), ...
    'Input ''lbs_pos'' must have 3 rows and n_ray columns.' );
assert_throws( @() out2( fc, tx, rx, az, el, rx, [ 1; 1 ] ), 'Wrong number of output arguments.' );
assert_throws( @() quadriga_lib.screen_loss( fc, tx, rx, az, el, rx, [ 1; 0 ] ), ...
    'Input ''screen_size'' must be finite and > 0.' );
assert_throws( @() quadriga_lib.screen_loss( fc, tx, rx, az, el, rx, [ 1; 1 ], 3 ), ...
    'Input ''path_type'' must be 0, 1 or 2.' );

end

function out2(varargin)
[~, ~] = quadriga_lib.screen_loss( varargin{:} ); %#ok<ASGLU>
end

function assert_throws(fn, expected)
try
    fn();
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expected)) %#ok<STREMP>
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expected, '", GOT: "', ME.message, '"']);
    end
end
end
