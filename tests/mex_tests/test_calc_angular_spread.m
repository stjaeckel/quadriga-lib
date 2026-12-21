% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_calc_angular_spread()
% MEX interface test for quadriga_lib.calc_angular_spread.
% Physics validation lives in the Catch2 suite (test_calc_angular_spread.cpp).

%% Single path returns zero spread
az = 0.5;
el = 0.3;
powers = 1.0;
[as, es, orient] = quadriga_lib.calc_angular_spread(az, el, powers, [], 'rotate');
assertElementsAlmostEqual(as, 0.0, 'absolute', 1e-10);
assertElementsAlmostEqual(es, 0.0, 'absolute', 1e-10);
assertElementsAlmostEqual(orient(3,1), 0.5, 'absolute', 1e-10);   % heading ~ azimuth
assertElementsAlmostEqual(orient(2,1), -0.3, 'absolute', 1e-10);  % tilt = -elevation (a positive tilt points down)

%% Two symmetric azimuth paths
az = [0.1; -0.1];
el = [0.0; 0.0];
powers = [1.0; 1.0];
[as, es, orient] = quadriga_lib.calc_angular_spread(az, el, powers, [], 'rotate');
assertElementsAlmostEqual(as, 0.1, 'absolute', 1e-6);
assertElementsAlmostEqual(es, 0.0, 'absolute', 1e-6);
assertElementsAlmostEqual(orient(3,1), 0.0, 'absolute', 1e-6);

% Without output argument, the first output goes to ans
as1 = quadriga_lib.calc_angular_spread(az, el, powers, [], 'rotate');
quadriga_lib.calc_angular_spread(az, el, powers, [], 'rotate');
assertEqual( ans, as1 );

%% Two symmetric elevation paths
az = [0.0; 0.0];
el = [0.2; -0.2];
powers = [1.0; 1.0];
[as, es, orient, phi, theta] = quadriga_lib.calc_angular_spread(az, el, powers, [], {'rotate', 'bank'});
assertEqual(size(phi), [2, 1]);
assertEqual(size(theta), [2, 1]);
% After bank rotation, AS >= ES
assertTrue(as >= es - 1e-6);
% Total angular extent preserved
total = sqrt(as^2 + es^2);
assertElementsAlmostEqual(total, 0.2, 'absolute', 1e-4);

%% Pole paths (near zenith)
az = [0.0; pi/2; pi; -pi/2];
el = [1.4; 1.4; 1.4; 1.4];
powers = [1.0; 1.0; 1.0; 1.0];
[as, es] = quadriga_lib.calc_angular_spread(az, el, powers, [], 'rotate');
assertTrue(as < 0.5);
assertTrue(es < 0.5);

%% Multiple CIRs with same path count (2 CIRs, 3 paths each)
az = [0.1, 0.2; -0.1, -0.2; 0.0, 0.0];
el = zeros(3, 2);
powers = ones(3, 2);
[as, es, orient, phi, theta] = quadriga_lib.calc_angular_spread(az, el, powers, [], 'rotate');
assertEqual(size(as), [2, 1]);
assertEqual(size(orient), [3, 2]);
assertEqual(size(phi), [3, 2]);
assertTrue(as(2) > as(1));

%% No bank angle calculation
az = [0.0; 0.0];
el = [0.2; -0.2];
powers = [1.0; 1.0];
[as_bank, ~, orient_bank] = quadriga_lib.calc_angular_spread(az, el, powers, [], {'rotate', 'bank'});
[as_nobank, ~, orient_nobank] = quadriga_lib.calc_angular_spread(az, el, powers, [], 'rotate');
assertElementsAlmostEqual(orient_nobank(1,1), 0.0, 'absolute', 1e-10);
assertTrue(as_bank >= as_nobank - 1e-6);

%% Without rotation
az = [0.1; -0.1; 0.05];
el = [0.2; -0.2; 0.0];
powers = [1.0; 1.0; 1.0];
[as_raw, es_raw, orient_raw, phi_raw, theta_raw] = quadriga_lib.calc_angular_spread(az, el, powers, [], {});
assertElementsAlmostEqual(orient_raw(:,1), [0; 0; 0], 'absolute', 1e-10);
assertElementsAlmostEqual(phi_raw, az, 'absolute', 1e-14);
assertElementsAlmostEqual(theta_raw, el, 'absolute', 1e-14);

%% Quantization groups nearby paths
az = [0.0; 0.01];
el = [0.0; 0.0];
powers = [1.0; 1.0];
[as_raw] = quadriga_lib.calc_angular_spread(az, el, powers, [], {'rotate', 'bank'}, 0.0);
[as_quant] = quadriga_lib.calc_angular_spread(az, el, powers, [], {'rotate', 'bank'}, 3.0);
assertTrue(as_quant <= as_raw + 1e-8);

%% Wrap-around at +/- pi
az = [3.0; -3.0];
el = [0.0; 0.0];
powers = [1.0; 1.0];
[as] = quadriga_lib.calc_angular_spread(az, el, powers);
gap = 2 * (pi - 3.0);
assertTrue(as < gap);
assertTrue(as > 0);

%% Output shapes for 1 CIR, 5 paths
az = [0.3; -0.2; 0.1; -0.4; 0.0];
el = [0.1; -0.1; 0.05; -0.05; 0.0];
powers = ones(5, 1);
[as, es, orient, phi, theta] = quadriga_lib.calc_angular_spread(az, el, powers, [], 'rotate');
assertEqual(size(as), [1, 1]);
assertEqual(size(es), [1, 1]);
assertEqual(size(orient), [3, 1]);
assertEqual(size(phi), [5, 1]);
assertEqual(size(theta), [5, 1]);

%% Rotated angles in valid range
assertTrue(all(phi >= -pi - 0.01));
assertTrue(all(phi <= pi + 0.01));
assertTrue(all(theta >= -pi/2 - 0.01));
assertTrue(all(theta <= pi/2 + 0.01));

%% Error: too few arguments
failed = false;
try
    [~] = quadriga_lib.calc_angular_spread(az, el);
catch ME
    failed = ~isempty(strfind(ME.message, 'Wrong number of input arguments.'));
end
assertTrue( failed );

%% quantize_deg must be 0 or a finite value >= 1e-3 deg
failed = false;
try
    [as_q] = quadriga_lib.calc_angular_spread([0.1; 0.2], [0; 0.05], [1; 1], [], {'rotate', 'bank'}, 1e-8);
catch ME
    failed = ~isempty(strfind(ME.message, 'quantize'));
end
assertTrue( failed );
as_q = quadriga_lib.calc_angular_spread([0.1; 0.2], [0; 0.05], [1; 1], [], {'rotate', 'bank'}, 1e-3);
assertTrue( isfinite(as_q) );

%% Defaults: no flags, i.e. no rotation and no bank angle (the C++ defaults; same values in C++ and Python)
az = [0.1; 2.9; -3.0]; el = [0.1; -0.2; 0.3]; pw = [1; 0.8; 0.5];
[as, es] = quadriga_lib.calc_angular_spread(az, el, pw);
[as0, es0] = quadriga_lib.calc_angular_spread(az, el, pw, [], {});
assertEqual( [as, es], [as0, es0] );
assertElementsAlmostEqual( [as, es], [1.627282, 0.190512], 'absolute', 1e-6 );

%% Definition: equal paths at 0 and +/-170 deg tell the three definitions apart
az = [0; 170; -170] * pi/180; el = zeros(3,1); pw = ones(3,1);
s_rms = sqrt((180^2 + 2 * 10^2) / 3) * pi/180;
s_25996 = sqrt((70^2 + 50^2 + 120^2) / 3) * pi/180;
s_38901 = sqrt(-2 * log((2 * cos(10 * pi/180) - 1) / 3));
as = quadriga_lib.calc_angular_spread(az, el, pw);
assertElementsAlmostEqual( as, s_rms, 'absolute', 1e-10 );
as = quadriga_lib.calc_angular_spread(az, el, pw, 'rms', [], []);
assertElementsAlmostEqual( as, s_rms, 'absolute', 1e-10 );
as = quadriga_lib.calc_angular_spread(az, el, pw, []);
assertElementsAlmostEqual( as, s_rms, 'absolute', 1e-10 );
as = quadriga_lib.calc_angular_spread(az, el, pw, '', {}, 0); % '' is the default, too
assertElementsAlmostEqual( as, s_rms, 'absolute', 1e-10 );
as = quadriga_lib.calc_angular_spread(az, el, pw, '25.996');
assertElementsAlmostEqual( as, s_25996, 'absolute', 1e-10 );
as = quadriga_lib.calc_angular_spread(az, el, pw, '38.901', {}, 0);
assertElementsAlmostEqual( as, s_38901, 'absolute', 1e-10 );

failed = false;
try
    [~] = quadriga_lib.calc_angular_spread(az, el, pw, 'circular');
catch ME
    failed = ~isempty(strfind(ME.message, '''definition'''));
end
assertTrue( failed );

failed = false;
try
    [~] = quadriga_lib.calc_angular_spread(az, el, pw, 'rms', [], [], 1);
catch ME
    failed = ~isempty(strfind(ME.message, 'Wrong number of input arguments.'));
end
assertTrue( failed );

end
